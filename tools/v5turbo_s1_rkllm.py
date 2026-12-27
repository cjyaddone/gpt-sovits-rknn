"""Prepare an S1 Hugging Face adapter and probe RKLLM custom-model conversion."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from v5turbo_s1_rkllm_model import S1Config, S1ForCausalLM


def prepare(args):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast
    from v5turbo_s1 import load_s1, prefill_input, read_tokens

    model, config = load_s1(args.weights)
    s1 = config["model"]
    cfg = S1Config(
        architectures=["S1ForCausalLM"], hidden_size=s1["hidden_dim"], intermediate_size=s1["linear_units"],
        num_hidden_layers=s1["n_layer"], num_attention_heads=s1["head"], num_key_value_heads=s1["head"],
        head_dim=s1["hidden_dim"] // s1["head"], vocab_size=s1["vocab_size"], max_position_embeddings=2048,
        eos_token_id=s1["EOS"], bos_token_id=0, pad_token_id=0, tie_word_embeddings=False,
        layer_norm_eps=model.h.layers[0].norm1.eps, rms_norm_eps=model.h.layers[0].norm1.eps,
        hidden_act="relu", attention_bias=True, is_decoder=True,
        auto_map={"AutoConfig": "v5turbo_s1_rkllm_model.S1Config",
                  "AutoModelForCausalLM": "v5turbo_s1_rkllm_model.S1ForCausalLM"},
    )
    adapter = S1ForCausalLM(cfg).eval()
    converted = {"model.embed_tokens.weight": model.ar_audio_embedding.word_embeddings.weight,
                 "lm_head.weight": model.ar_predict_layer.weight}
    for i, layer in enumerate(model.h.layers):
        prefix = f"model.layers.{i}."
        converted[prefix + "self_attn.qkv_proj.weight"] = layer.self_attn.in_proj_weight
        converted[prefix + "self_attn.qkv_proj.bias"] = layer.self_attn.in_proj_bias
        for name, module in (("self_attn.o_proj", layer.self_attn.out_proj), ("attn_post_norm", layer.norm1),
                             ("ffn_post_norm", layer.norm2), ("mlp.up_proj", layer.linear1), ("mlp.down_proj", layer.linear2)):
            for suffix, value in module.state_dict().items():
                converted[prefix + name + "." + suffix] = value
    adapter.load_state_dict(converted)
    phones, prompt, target = read_tokens(args.tokens)
    embedded, original_mask = prefill_input(model, phones, prompt)
    output = adapter(inputs_embeds=embedded, attention_mask=~original_mask, output_hidden_states=True)
    hidden, keys, values = model.t2s_transformer.process_prompt(embedded, original_mask)
    torch.testing.assert_close(output.hidden_states[-1], hidden, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output.logits, model.ar_predict_layer(hidden), atol=2e-5, rtol=2e-5)
    prefill_error = (output.logits - model.ar_predict_layer(hidden)).abs().max().item()
    adapter_cache = output.past_key_values
    decode_error = []
    decode_embeddings = []
    for i, token in enumerate(target[:10]):
        pos = prompt.shape[1] + i
        position = model.ar_audio_position
        embedding = model.ar_audio_embedding(token.reshape(1, 1)) * position.x_scale + position.alpha * position.pe[:, pos:pos + 1]
        decode_embeddings.append(embedding)
        output = adapter(inputs_embeds=embedding, past_key_values=adapter_cache)
        adapter_cache = output.past_key_values
        hidden, keys, values = model.t2s_transformer.decode_next_token(embedding, keys, values)
        expected = model.ar_predict_layer(hidden)
        torch.testing.assert_close(output.logits, expected, atol=2e-5, rtol=2e-5)
        decode_error.append((output.logits - expected).abs().max().item())
    args.output.mkdir(parents=True, exist_ok=True)
    embedded.numpy().astype("<f4", copy=False).tofile(args.output / "embedded.f32")
    torch.cat(decode_embeddings, dim=1).numpy().astype("<f4", copy=False).tofile(args.output / "advance.f32")
    if args.diagnostic_output_norm:
        cfg.diagnostic_output_norm = True
        diagnostic = S1ForCausalLM(cfg).eval()
        missing, unexpected = diagnostic.load_state_dict(adapter.state_dict(), strict=False)
        if set(missing) != {"model.norm.weight", "model.norm.bias"} or unexpected:
            raise RuntimeError("Diagnostic changed parameters outside the extra output norm")
        adapter = diagnostic
    cfg.save_pretrained(args.output)
    shutil.copyfile(Path(__file__).with_name("v5turbo_s1_rkllm_model.py"),
                    args.output / "v5turbo_s1_rkllm_model.py")
    save_file(adapter.state_dict(), str(args.output / "model.safetensors"), metadata={"format": "pt"})
    vocabulary = {f"s{i}": i for i in range(cfg.vocab_size)}
    # Tokenizer metadata satisfies local HF loading. Numerical comparisons use S1 embeddings directly.
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="s0")),
                                        unk_token="s0", bos_token="s0", eos_token=f"s{cfg.eos_token_id}", pad_token="s0")
    tokenizer.save_pretrained(args.output)
    mapping = {"BLOCKNAME": "S1Layer", "TOKEN_EMBD": "embed_tokens", "ATTN_NORM": "", "ATTN_Q": "", "ATTN_K": "",
               "ATTN_V": "", "ATTN_QKV": "self_attn.qkv_proj", "ATTN_KV": "", "KV_CONTINUOUS": "true",
               "ATTN_OUT": "self_attn.o_proj", "ATTN_POST_NORM": "attn_post_norm", "FFN_NORM": "",
               "FFN_UP": "mlp.up_proj", "FFN_GATE": "", "ACT_TYPE": "relu", "FFN_DOWN": "mlp.down_proj",
               "FFN_POST_NORM": "ffn_post_norm", "OUTPUT_NORM": "norm" if args.diagnostic_output_norm else "",
               "OUTPUT": "lm_head"}
    (args.output / "custom_config.json").write_text(json.dumps(mapping, indent=2) + "\n")
    (args.output / "adapter-parity.json").write_text(json.dumps(
        {"prefill_positions": embedded.shape[1], "checked_before_extra_output_norm": args.diagnostic_output_norm,
         "prefill_logit_max_abs": prefill_error,
         "decode_logit_max_abs": decode_error}, indent=2) + "\n")


def convert(args):
    from rkllm.api import RKLLM

    tool = RKLLM()
    results = {}
    source = args.output.resolve()
    try:
        results["load_huggingface"] = tool.load_huggingface(
            model=str(source), device="cpu", dtype="float32", custom_config=str(source / "custom_config.json"))
        if results["load_huggingface"] == 0:
            results["build"] = tool.build(do_quantization=False, target_platform="rk3588")
        if results.get("build") == 0:
            results["export"] = tool.export_rkllm(str(source / "s1-probe.rkllm"), export_tokenizer=False)
    finally:
        (source / "conversion.json").write_text(json.dumps(results, indent=2) + "\n")
    if not results or any(result != 0 for result in results.values()):
        raise SystemExit(1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "convert"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic-output-norm", action="store_true",
                        help="Add a non-equivalent output norm to test which SDK checks follow model loading.")
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.command == "prepare" and (not args.weights or not args.tokens):
        parser.error("prepare requires --weights and --tokens")
    (prepare if args.command == "prepare" else convert)(args)


if __name__ == "__main__":
    main()
