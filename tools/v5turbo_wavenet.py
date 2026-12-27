"""Export and run the S2 WaveNet conditioning encoder as fixed-size, haloed tiles."""

import argparse
import ctypes
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def tiled_forward(run, x, mask, speaker, frames, radius):
    """Keep only tile cores; discard the exports' artificial convolution boundaries."""
    core = frames - 2 * radius
    if core <= 0 or x.shape[-1] == 0:
        raise ValueError("Invalid WaveNet tile size")
    results = []
    for start in range(0, x.shape[-1], core):
        end = min(start + core, x.shape[-1])
        low, high = max(0, start - radius), min(x.shape[-1], end + radius)
        padding = frames - (high - low)
        out = run(F.pad(x[..., low:high], (0, padding)), F.pad(mask[..., low:high], (0, padding)), speaker)
        results.append(out[..., start - low:end - low])
    return torch.cat(results, dim=-1)


class RKNNWaveNet(nn.Module):
    def __init__(self, model, library, frames=512, radius=16):
        super().__init__()
        self.frames, self.radius = frames, radius
        ctx, ptr, size = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32
        self.lib = ctypes.CDLL(str(library.resolve()))
        self.lib.v5_acoustic_open.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctx))
        self.lib.v5_acoustic_close.argtypes = (ctx,)
        self.lib.v5_wavenet_run.argtypes = (ctx, ptr, ptr, ptr, size, size, ptr)
        self.context = ctx()
        if self.lib.v5_acoustic_open(bytes(model), ctypes.byref(self.context)):
            raise RuntimeError(f"Could not open WaveNet graph {model}")

    def forward(self, x, lengths, g=None):
        if x.shape[:2] != (1, 512) or x.device.type != "cpu" or x.dtype != torch.float32 or g is None:
            raise ValueError("WaveNet RKNN expects CPU FP32 batch one and a speaker condition")
        mask = (torch.arange(x.shape[-1])[None, None] < lengths[:, None, None]).float()
        speaker = g.contiguous().numpy()

        def run(tile, valid, _):
            a, b = tile.contiguous().numpy(), valid.contiguous().numpy()
            c = np.empty_like(a)
            code = self.lib.v5_wavenet_run(self.context, a.ctypes.data, b.ctypes.data, speaker.ctypes.data,
                                           self.frames, speaker.size, c.ctypes.data)
            if code:
                raise RuntimeError(f"WaveNet RKNN inference failed ({code})")
            return torch.from_numpy(c)

        return tiled_forward(run, x, mask, g, self.frames, self.radius), mask

    def close(self):
        self.lib.v5_acoustic_close(self.context)


@torch.inference_mode()
def export(args):
    import onnx
    import onnxruntime as ort
    from v5turbo_baseline import load_sovits

    class Export(nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, x, mask, speaker):
            x = self.encoder.pre(x) * mask
            x = self.encoder.enc(x, mask, g=speaker)
            return self.encoder.proj(x) * mask

    class Conv2dExport(Export):
        @staticmethod
        def conv(value, layer):
            return F.conv2d(value, layer.weight[:, :, None, :], layer.bias,
                            padding=(0, layer.padding[0]), dilation=(1, layer.dilation[0]))

        def forward(self, x, mask, speaker):
            encoder, mask = self.encoder, mask.unsqueeze(2)
            wn = encoder.enc
            x = self.conv(x.unsqueeze(2), encoder.pre) * mask
            condition = self.conv(speaker.unsqueeze(2), wn.cond_layer)
            output = torch.zeros_like(x)
            for index, (gate, skip) in enumerate(zip(wn.in_layers, wn.res_skip_layers, strict=True)):
                low = index * 2 * wn.hidden_channels
                z = self.conv(x, gate) + condition[:, low:low + 2 * wn.hidden_channels]
                act, sigmoid = z.split(wn.hidden_channels, dim=1)
                value = self.conv(act.tanh() * sigmoid.sigmoid(), skip)
                if index != wn.n_layers - 1:
                    residual, value = value.split(wn.hidden_channels, dim=1)
                    x = (x + residual) * mask
                output = output + value
            return (self.conv(output * mask, encoder.proj) * mask).squeeze(2)

    torch.set_num_threads(4)
    model = load_sovits(args.weights, torch.device("cpu"), torch.float32).wns1
    model.enc.remove_weight_norm()
    graph = (Conv2dExport if args.conv2d else Export)(model).eval()
    radius = sum(layer.padding[0] for layer in model.enc.in_layers)
    if radius != 16:
        raise ValueError(f"Expected V5 Turbo WaveNet radius 16, found {radius}")
    generator = torch.Generator().manual_seed(876)
    speaker = torch.randn((1, model.gin_channels, 1), generator=generator) * 0.25
    signal = torch.randn((1, 512, args.frames * 2 + 49), generator=generator) * 0.3
    lengths = torch.tensor([signal.shape[-1] - 12])
    mask = (torch.arange(signal.shape[-1])[None, None] < lengths[:, None, None]).float()
    expected = model(signal, lengths, speaker)[0]
    torch.testing.assert_close(tiled_forward(graph, signal, mask, speaker, args.frames, radius), expected,
                               rtol=2e-4, atol=3e-5)
    inputs = (signal[..., :args.frames].contiguous(), mask[..., :args.frames].contiguous(), speaker)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(graph, inputs, str(args.output), input_names=("features", "mask", "speaker"),
                      output_names=("conditioning",), opset_version=17, dynamo=False)
    onnx.checker.check_model(str(args.output))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.output), sess_options=options, providers=["CPUExecutionProvider"])
    result, = session.run(None, dict(zip(("features", "mask", "speaker"), (item.numpy() for item in inputs))))
    np.testing.assert_allclose(result, graph(*inputs).numpy(), rtol=3e-4, atol=4e-5)
    print(f"Verified static ONNX; halo-stitched PyTorch matches full WaveNet (radius {radius}).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=512)
    parser.add_argument("--conv2d", action="store_true", help="Use explicit NCHW 2-D convolutions internally")
    export(parser.parse_args())
