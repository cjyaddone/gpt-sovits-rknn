"""Incremental ARM S1 with a fixed-capacity KV cache and per-row int8 projections."""

import ctypes as ct
from pathlib import Path

import torch


class Matrix(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("weights", "scales", "bias")]


class Layer(ct.Structure):
    _fields_ = ([(name, Matrix) for name in ("qkv", "output", "up", "down")]
                + [(name, ct.c_void_p) for name in ("gain1", "offset1", "gain2", "offset2")]
                + [("eps1", ct.c_float), ("eps2", ct.c_float)])


class ArmDecoder:
    def __init__(self, s1, threads=4):
        if (s1.num_layers, s1.num_head, s1.model_dim, s1.norm_first) != (24, 16, 512, False):
            raise ValueError("Expected the 24-layer post-norm S1")
        self.prefill = s1.t2s_transformer.process_prompt
        self.threads = threads
        self.weights = []
        self.layers = (Layer * 24)()
        for i, block in enumerate(s1.h.layers):
            attn = block.self_attn
            self.layers[i] = Layer(
                self.matrix(attn.in_proj_weight, attn.in_proj_bias, 1536, 512),
                self.matrix(attn.out_proj.weight, attn.out_proj.bias, 512, 512),
                self.matrix(block.linear1.weight, block.linear1.bias, 2048, 512),
                self.matrix(block.linear2.weight, block.linear2.bias, 512, 2048),
                self.pin(block.norm1.weight), self.pin(block.norm1.bias),
                self.pin(block.norm2.weight), self.pin(block.norm2.bias),
                block.norm1.eps, block.norm2.eps,
            )
        self.decode = ct.CDLL(str(Path(__file__).with_name("libv5_ar.so"))).ar_decode
        self.decode.argtypes = [ct.POINTER(Layer), ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_int]
        self.decode.restype = ct.c_int

    def pin(self, tensor):
        tensor = tensor.detach().cpu().contiguous()
        self.weights.append(tensor)
        return tensor.data_ptr()

    def matrix(self, weights, bias, rows, cols):
        if weights.shape != (rows, cols) or bias.shape != (rows,) or bias.dtype != torch.float32:
            raise ValueError("Unexpected ARM projection")
        scales = weights.abs().amax(dim=1).clamp_min(1e-12) / 127
        quantized = (weights / scales[:, None]).round().clamp_(-127, 127).to(torch.int8)
        return Matrix(self.pin(quantized), self.pin(scales), self.pin(bias))

    def process_prompt(self, x, mask, padding=None):
        out, keys, values = self.prefill(x, mask, padding)
        pos = x.shape[1]
        cache = torch.empty(24, 2, pos + 512, 512)
        for layer, (key, value) in enumerate(zip(keys, values, strict=True)):
            cache[layer, 0, :pos].copy_(key[0])
            cache[layer, 1, :pos].copy_(value[0])
        return out, cache, pos

    def decode_next_token(self, x, cache, pos):
        if x.shape != (1, 1, 512) or x.dtype != torch.float32 or x.device.type != "cpu":
            raise ValueError("Expected one FP32 S1 token")
        out = x.contiguous().clone()
        if self.decode(self.layers, out.data_ptr(), cache.data_ptr(), cache.shape[2], pos, self.threads):
            raise ValueError("S1 exceeded its streaming context")
        return out, cache, pos + 1
