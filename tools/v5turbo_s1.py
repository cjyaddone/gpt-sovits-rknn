"""Export S1 prefill and test the original GPT sampler with external K/V on RK3588."""

import argparse
import ctypes
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "GPT_SoVITS")]
from AR.models.t2s_model import Text2SemanticDecoder


def load_s1(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    config = checkpoint["config"]
    model = Text2SemanticDecoder(config)
    model.load_state_dict({k.removeprefix("model."): v for k, v in checkpoint["weight"].items()})
    return model.eval(), config


def read_tokens(path):
    with np.load(path, allow_pickle=False) as tokens:
        phones = torch.from_numpy(np.concatenate([tokens["reference_phones"], tokens["target_phones"]], axis=1))
        prompt = torch.from_numpy(tokens["reference_tokens"].squeeze(1))
        return phones, prompt, torch.from_numpy(tokens["target_tokens"].reshape(-1))


def prefill_input(model, phones, prompt):
    text = model.ar_text_position(model.ar_text_embedding(phones) + model.bert_proj(torch.zeros(1, phones.shape[1], 1024)))
    audio = model.ar_audio_position(model.ar_audio_embedding(prompt))
    text_len, audio_len = phones.shape[1], prompt.shape[1]
    text_mask = F.pad(torch.zeros(text_len, text_len, dtype=torch.bool), (0, audio_len), value=True)
    audio_mask = F.pad(torch.ones(audio_len, audio_len, dtype=torch.bool).triu(1), (text_len, 0))
    return torch.cat((text, audio), dim=1), torch.cat((text_mask, audio_mask))[None, None]


class Prefill(nn.Module):
    def __init__(self, model, blocked):
        super().__init__()
        self.layers = model.h.layers
        self.width = model.model_dim
        self.heads = model.num_head
        self.scale = (self.width // self.heads) ** -0.5
        self.register_buffer("attention_bias", torch.zeros(blocked.shape).masked_fill(blocked, -10000))

    def forward(self, embedded):
        x = embedded
        keys, values = [], []
        for layer in self.layers:
            proj = layer.self_attn
            q, k, v = F.linear(x, proj.in_proj_weight, proj.in_proj_bias).chunk(3, dim=-1)
            keys.append(k)
            values.append(v)
            q, k, v = [z.reshape(1, -1, self.heads, self.width // self.heads).transpose(1, 2) for z in (q, k, v)]
            weights = ((q @ k.transpose(-2, -1)) * self.scale + self.attention_bias).softmax(dim=-1)
            attended = (weights @ v).transpose(1, 2).reshape(1, -1, self.width)
            x = layer.norm1(x + proj.out_proj(attended))
            x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))
        return x[:, -1:, :], torch.stack(keys, dim=1), torch.stack(values, dim=1)


class Decode(nn.Module):
    """Take a fixed capacity K/V cache and return only the new position."""

    def __init__(self, model, layers=None, variant="baseline"):
        super().__init__()
        self.layers = model.h.layers if layers is None else model.h.layers[:layers]
        self.width = model.model_dim
        self.heads = model.num_head
        self.scale = (self.width // self.heads) ** -0.5
        self.native_cache = variant in ("native", "combined", "native-value-free")
        self.concat_free = variant in ("concat-free", "combined")
        self.value_concat_free = variant == "native-value-free"

    def split_heads(self, x):
        return x.reshape(1, -1, self.heads, self.width // self.heads).transpose(1, 2)

    def forward(self, embedded, history_keys, history_values, history_bias):
        x = embedded
        keys, values = [], []
        if self.native_cache:
            key_layers = history_keys.split(self.heads, dim=1)
            value_layers = history_values.split(self.heads, dim=1)
        for i, layer in enumerate(self.layers):
            proj = layer.self_attn
            q, k, v = F.linear(x, proj.in_proj_weight, proj.in_proj_bias).chunk(3, dim=-1)
            keys.append(k)
            values.append(v)
            q = self.split_heads(q)
            if self.native_cache:
                history_k, history_v = key_layers[i], value_layers[i]
            else:
                history_k = self.split_heads(history_keys[:, i]).transpose(-2, -1)
                history_v = self.split_heads(history_values[:, i])
            scores = (q @ history_k) * self.scale + history_bias
            current = (q @ self.split_heads(k).transpose(-2, -1)) * self.scale
            current_v = self.split_heads(v)
            if self.concat_free:
                # Use a shared maximum and denominator for history and the new position.
                center = torch.maximum(scores.amax(dim=-1, keepdim=True), current)
                past_exp, current_exp = (scores - center).exp(), (current - center).exp()
                total = past_exp.sum(dim=-1, keepdim=True) + current_exp
                attended = (past_exp / total) @ history_v + (current_exp / total) * current_v
            elif self.value_concat_free:
                weights = torch.cat((scores, current), dim=-1).softmax(dim=-1)
                attended = weights[..., :-1] @ history_v + weights[..., -1:] * current_v
            else:
                weights = torch.cat((scores, current), dim=-1).softmax(dim=-1)
                attended = weights @ torch.cat((history_v, current_v), dim=2)
            attended = attended.transpose(1, 2).reshape(1, 1, self.width)
            x = layer.norm1(x + proj.out_proj(attended))
            x = layer.norm2(x + layer.linear2(F.relu(layer.linear1(x))))
        return x, torch.stack(keys, dim=1), torch.stack(values, dim=1)


def pack_decode_cache(keys, values, heads):
    """Pack canonical [B,L,T,D] caches as K[B,L*H,d,T] and V[B,L*H,T,d]."""
    def split(x):
        return x.unflatten(-1, (heads, x.shape[-1] // heads)).transpose(2, 3).flatten(1, 2)
    return split(keys).transpose(-2, -1).contiguous(), split(values).contiguous()


def export(args, model, config):
    import onnx
    import onnxruntime as ort

    phones, prompt, target = read_tokens(args.tokens[0])
    embedded, mask = prefill_input(model, phones, prompt)
    hidden, keys, values = model.t2s_transformer.process_prompt(embedded, mask)
    if args.command == "export-decode":
        active = args.active_history if args.active_history is not None else embedded.shape[1]
        if not 0 < active <= min(args.capacity, embedded.shape[1]) or not target.numel():
            raise ValueError("Decode requires a nonempty target and capacity for its prefilling sequence")
        keys = [value[:, :active].contiguous() for value in keys]
        values = [value[:, :active].contiguous() for value in values]
        position = model.ar_audio_position
        n = prompt.shape[1]
        next_embedding = model.ar_audio_embedding(target[None, :1]) * position.x_scale + position.alpha * position.pe[:, n:n+1]
        pad = args.capacity - active
        padded_keys = F.pad(torch.stack(keys, dim=1), (0, 0, 0, pad))
        padded_values = F.pad(torch.stack(values, dim=1), (0, 0, 0, pad))
        bias = F.pad(torch.zeros(1, 1, 1, active), (0, pad), value=-10000)
        if args.layers is None:
            hidden, new_keys, new_values = model.t2s_transformer.decode_next_token(next_embedding, keys, values)
        else:
            hidden = next_embedding
            new_keys, new_values = [], []
            for layer, key, value in zip(model.t2s_transformer.blocks[:args.layers], keys, values):
                hidden, key, value = layer.decode_next_token(hidden, key, value)
                new_keys.append(key)
                new_values.append(value)
            padded_keys, padded_values = padded_keys[:, :args.layers], padded_values[:, :args.layers]
        expected = (hidden, torch.stack([v[:, -1:] for v in new_keys], dim=1),
                    torch.stack([v[:, -1:] for v in new_values], dim=1))
        wrapper = Decode(model, args.layers, args.decode_variant).eval()
        if wrapper.native_cache:
            padded_keys, padded_values = pack_decode_cache(padded_keys, padded_values, model.num_head)
        inputs = (next_embedding, padded_keys, padded_values, bias)
        input_names = ("embedded", "history_keys", "history_values", "history_bias")
        stem = "decode"
    else:
        expected = (hidden[:, -1:], torch.stack(keys, dim=1), torch.stack(values, dim=1))
        inputs = (embedded,)
        input_names = ("embedded",)
        wrapper = Prefill(model, mask).eval()
        stem = "prefill"
    for output, reference in zip(wrapper(*inputs), expected):
        torch.testing.assert_close(output, reference, rtol=1e-4, atol=2e-4)
    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / f"{stem}.onnx"
    names = ("hidden", "keys", "values")
    dynamic_axes = None
    if args.dynamic_history:
        if stem != "decode" or not wrapper.native_cache:
            raise ValueError("Dynamic history requires an attention-layout decode variant")
        dynamic_axes = {"history_keys": {3: "history_length"}, "history_values": {2: "history_length"},
                        "history_bias": {3: "history_length"}}
    torch.onnx.export(
        wrapper, inputs, str(onnx_path), input_names=input_names,
        output_names=names, dynamic_axes=dynamic_axes, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(str(onnx_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    input_arrays = {name: value.numpy() for name, value in zip(input_names, inputs)}
    result = session.run(None, input_arrays)
    for name, output, reference in zip(names, result, expected):
        np.testing.assert_allclose(output, reference.numpy(), rtol=1e-4, atol=2e-4)
        reference.numpy().astype("<f4", copy=False).tofile(args.output / f"cpu-{name}.f32")
    for name, value in input_arrays.items():
        value.astype("<f4", copy=False).tofile(args.output / f"{name}.f32")
    if stem == "decode" and args.layers is None:
        model.ar_predict_layer(expected[0]).numpy().astype("<f4", copy=False).tofile(args.output / "cpu-logits.f32")
    if stem == "prefill":
        np.savez(args.output / "prefill-prompt.npz", phones=phones.numpy(), prompt=prompt.numpy())
    summary = {"input_shapes": {n: list(v.shape) for n, v in input_arrays.items()},
               "output_shapes": {n: list(v.shape) for n, v in zip(names, expected)},
               "model": config["model"], "onnx_vs_original_max_abs": {
                   n: float(np.max(np.abs(v - ref.numpy()))) for n, v, ref in zip(names, result, expected)}}
    if stem == "decode":
        summary["active_history"] = active
        summary["exported_layers"] = len(wrapper.layers)
        summary["decode_variant"] = args.decode_variant
        summary["cache_layout"] = "attention" if wrapper.native_cache else "canonical"
    (args.output / "export.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


class ProfileS1:
    """Intercept the two transformer calls while leaving the original S1 sampler intact."""

    def __init__(self, transformer, external, accelerator=None):
        self.transformer = transformer
        self.external = external
        self.accelerator = accelerator
        self.prefill_ms = None
        self.decode_ms = []

    def process_prompt(self, x, mask, padding):
        if self.external is not None:
            if self.accelerator is not None:
                self.accelerator.reset(*self.external[1:])
            return self.external
        start = perf_counter()
        result = self.transformer.process_prompt(x, mask, padding)
        self.prefill_ms = (perf_counter() - start) * 1000
        return result

    def decode_next_token(self, x, keys, values):
        start = perf_counter()
        if self.accelerator is None:
            result = self.transformer.decode_next_token(x, keys, values)
        else:
            result = self.accelerator.run(x), keys, values
        self.decode_ms.append((perf_counter() - start) * 1000)
        return result


def raw(directory, name, shape):
    return torch.from_numpy(np.fromfile(directory / f"{name}.f32", dtype="<f4").reshape(shape))


class BoardDecode:
    def __init__(self, library, model, layers, width, capacity):
        self.driver = ctypes.CDLL(str(library.resolve()))
        self.driver.s1_open_decode.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint64))
        self.driver.s1_close_decode.argtypes = (ctypes.c_uint64,)
        self.driver.s1_run_decode.argtypes = (
            ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
        )
        self.keys = np.empty((1, layers, capacity, width), dtype=np.float32)
        self.values = np.empty_like(self.keys)
        self.bias = np.empty((1, 1, 1, capacity), dtype=np.float32)
        self.outputs = (np.empty((1, 1, width), dtype=np.float32),
                        np.empty((1, layers, 1, width), dtype=np.float32),
                        np.empty((1, layers, 1, width), dtype=np.float32))
        self.context = ctypes.c_uint64()
        self.check(self.driver.s1_open_decode(bytes(model), ctypes.byref(self.context)))

    @staticmethod
    def check(status):
        if status != 0:
            raise RuntimeError(f"RKNN decode returned {status}")

    @staticmethod
    def buffers(arrays):
        return ((ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays)),
                (ctypes.c_uint32 * len(arrays))(*(a.nbytes for a in arrays)))

    def close(self):
        self.check(self.driver.s1_close_decode(self.context))

    def reset(self, keys, values):
        self.position = keys[0].shape[1]
        if self.position >= self.keys.shape[2]:
            raise ValueError("Prompt leaves no RKNN decode cache capacity")
        self.keys.fill(0)
        self.values.fill(0)
        self.keys[:, :, :self.position] = torch.stack(keys, dim=1).numpy()
        self.values[:, :, :self.position] = torch.stack(values, dim=1).numpy()
        self.bias.fill(-10000)
        self.bias[..., :self.position] = 0

    def run(self, embedded):
        if self.position >= self.keys.shape[2]:
            raise ValueError("RKNN decode cache capacity exhausted")
        embedded_array = embedded.contiguous().numpy()
        self.check(self.driver.s1_run_decode(
            self.context, *self.buffers((embedded_array, self.keys, self.values, self.bias)),
            *self.buffers(self.outputs),
        ))
        hidden, keys, values = self.outputs
        self.keys[:, :, self.position] = keys[:, :, 0]
        self.values[:, :, self.position] = values[:, :, 0]
        self.bias[..., self.position] = 0
        self.position += 1
        return torch.from_numpy(hidden)


def replay(args, model, config):
    transformer = model.t2s_transformer
    results = []
    for seed, path in zip(args.seeds, args.tokens):
        phones, prompt, expected = read_tokens(path)
        mid = config["model"]
        prefix_length = phones.shape[1] + prompt.shape[1]
        kv_shape = (1, mid["n_layer"], prefix_length, mid["hidden_dim"])
        report = {"seed": seed, "expected_count": expected.numel(), "input_prefix": prefix_length}
        if args.external:
            with np.load(args.external / "prefill-prompt.npz", allow_pickle=False) as saved:
                if not (np.array_equal(saved["phones"], phones.numpy()) and np.array_equal(saved["prompt"], prompt.numpy())):
                    raise ValueError("Saved RKNN prefill belongs to a different prompt")
            for name, shape in (("hidden", (1, 1, mid["hidden_dim"])), ("keys", kv_shape), ("values", kv_shape)):
                candidate = raw(args.external, "board-" + name, shape)
                reference = raw(args.external, "cpu-" + name, shape)
                if not torch.isfinite(candidate).all():
                    raise RuntimeError(f"Invalid board {name}")
                error = (candidate - reference).square().mean().sqrt() / reference.square().mean().sqrt()
                report[f"{name}_relative_rmse"] = error.item()
        modes = ["cpu"]
        if args.external:
            modes.append("hybrid")
        if args.decode_model:
            modes.append("npu_prefill_and_decode")
        for mode in modes:
            external = None
            if mode != "cpu":
                hidden = raw(args.external, "board-hidden", (1, 1, mid["hidden_dim"]))
                keys = list(raw(args.external, "board-keys", kv_shape).unbind(1))
                values = list(raw(args.external, "board-values", kv_shape).unbind(1))
                external = (hidden, keys, values)
                reference_hidden = raw(args.external, "cpu-hidden", hidden.shape)
                expected_logits = model.ar_predict_layer(reference_hidden)
                logits = model.ar_predict_layer(hidden)
                report["first_logits"] = {
                    "max_abs": (logits - expected_logits).abs().max().item(),
                    "top1_equal": logits.argmax().item() == expected_logits.argmax().item(),
                }
            accelerator = None
            try:
                if mode == "npu_prefill_and_decode":
                    accelerator = BoardDecode(args.decode_library, args.decode_model, mid["n_layer"],
                                              mid["hidden_dim"], args.capacity)
                profile = ProfileS1(transformer, external, accelerator)
                model.t2s_transformer = profile
                torch.manual_seed(seed)
                start = perf_counter()
                generated, count = model.infer_panel(
                    phones, torch.tensor([phones.shape[1]]), prompt, torch.zeros(1, 1024, phones.shape[1]),
                    top_k=15, top_p=1, temperature=1, early_stop_num=50 * config["data"]["max_sec"],
                )
                elapsed = (perf_counter() - start) * 1000
            finally:
                model.t2s_transformer = transformer
                if accelerator is not None:
                    accelerator.close()
            target = generated[0, -count:]
            prefix = min(target.numel(), expected.numel())
            matches = (target[:prefix] == expected[:prefix]).nonzero().numel()
            report[mode] = {"elapsed_ms": elapsed, "cpu_transformer_prefill_ms": profile.prefill_ms,
                            "decode_backend": "rknn" if accelerator else "cpu",
                            "decode_calls": len(profile.decode_ms), "decode_p50_ms": float(np.median(profile.decode_ms)),
                            "decode_sum_ms": sum(profile.decode_ms), "token_count": count,
                            "tokens_exact": bool(torch.equal(target, expected)), "same_position_tokens": matches,
                            "tokens": target.tolist()}
        results.append(report)
        print(json.dumps(report), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "replay.json").write_text(json.dumps(results, indent=2) + "\n")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "export-decode", "replay"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[875, 876])
    parser.add_argument("--external", type=Path, help="Directory of RKNN prefill outputs and CPU references for the same prompt.")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--capacity", type=int, default=448, help="Fixed decode K/V capacity.")
    parser.add_argument("--active-history", type=int, help="Use only this many real cached positions in the decode fixture.")
    parser.add_argument("--layers", type=int, help="Export the first N S1 layers for a diagnostic decode graph.")
    parser.add_argument("--decode-variant", choices=("baseline", "concat-free", "native", "combined", "native-value-free"),
                        default="baseline")
    parser.add_argument("--dynamic-history", action="store_true", help="Export a symbolic history length in the decode ONNX.")
    parser.add_argument("--decode-model", type=Path, help="RKNN decode graph to run in the original sampler.")
    parser.add_argument("--decode-library", type=Path, help="Shared library built from v5turbo_s1_board.c.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "replay" and len(args.tokens) != len(args.seeds):
        parser.error("Supply one token fixture per seed")
    if args.decode_model and (not args.decode_library or not args.external):
        parser.error("RKNN decode requires --decode-library and --external")
    torch.set_num_threads(args.threads)
    model, config = load_s1(args.weights)
    if args.layers is not None and (args.command != "export-decode" or not 1 <= args.layers <= model.num_layers):
        parser.error("--layers requires export-decode and a valid layer count")
    (replay if args.command == "replay" else export)(args, model, config)


if __name__ == "__main__":
    main()
