"""Hugging Face adapter for probing Rockchip's custom model converter."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast


class S1Config(PretrainedConfig):
    model_type = "gsv_s1_probe"


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.head_dim = cfg.hidden_size // self.heads
        self.qkv_proj = nn.Linear(cfg.hidden_size, 3 * cfg.hidden_size)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)

    def forward(self, hidden, mask, previous):
        query, key, value = [x.unflatten(-1, (self.heads, self.head_dim)).transpose(1, 2)
                             for x in self.qkv_proj(hidden).chunk(3, dim=-1)]
        if previous is not None:
            key = torch.cat((previous[0], key), dim=2)
            value = torch.cat((previous[1], value), dim=2)
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        return self.o_proj(output.transpose(1, 2).flatten(-2)), (key, value)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, hidden):
        return self.down_proj(F.relu(self.up_proj(hidden)))


class S1Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.attn_post_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.ffn_post_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, hidden, mask, cache):
        attention, cache = self.self_attn(hidden, mask, cache)
        hidden = self.attn_post_norm(hidden + attention)
        return self.ffn_post_norm(hidden + self.mlp(hidden)), cache


class S1Backbone(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(S1Layer(cfg) for _ in range(cfg.num_hidden_layers))
        if getattr(cfg, "diagnostic_output_norm", False):
            self.norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)


class S1ForCausalLM(PreTrainedModel):
    config_class = S1Config

    def __init__(self, config):
        super().__init__(config)
        self.model = S1Backbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None,
                past_key_values=None, output_hidden_states=False, **kwargs):
        # S1 input embeddings include positions. Prefill needs an explicit query/key mask.
        hidden = self.model.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if attention_mask is None and past_key_values is None:
            raise ValueError("S1 prefill requires a full attention mask, including the phoneme segment")
        caches = []
        for i, layer in enumerate(self.model.layers):
            previous = None if past_key_values is None else past_key_values[i]
            hidden, cache = layer(hidden, attention_mask, previous)
            caches.append(cache)
        if hasattr(self.model, "norm"):
            hidden = self.model.norm(hidden)
        return CausalLMOutputWithPast(logits=self.lm_head(hidden), past_key_values=tuple(caches),
                                     hidden_states=(hidden,) if output_hidden_states else None)
