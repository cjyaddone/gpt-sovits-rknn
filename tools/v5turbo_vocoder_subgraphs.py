"""Export real-activation probes and equivalent V5 Vocoder graph rewrites."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def packed_graphs(args):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from v5turbo_baseline import load_vocoder
    from module.modules import LRELU_SLOPE

    class Polyphase(nn.Module):
        def __init__(self, original):
            super().__init__()
            stride, = original.stride
            kernel, = original.kernel_size
            padding, = original.padding
            assert original.dilation == (1,) and original.groups == 1 and not any(original.output_padding)
            assert kernel == 2 * stride and stride % 2 == 0 and padding == stride // 2
            self.stride = stride
            self.channels = original.out_channels
            weights = original.weight.new_zeros(self.channels, stride, original.in_channels, 3)
            for phase in range(stride):
                for offset in (-1, 0, 1):
                    pos = phase + padding - offset * stride
                    if 0 <= pos < kernel:
                        weights[:, phase, :, offset+1] = original.weight[:, :, pos].T
            self.register_buffer("weights", weights.flatten(0, 1))
            self.register_buffer("bias", original.bias.repeat_interleave(stride))

        def forward(self, value):
            result = F.conv1d(value, self.weights, self.bias, padding=1)
            return result.reshape(value.shape[0], self.channels, self.stride, value.shape[-1]).transpose(-1, -2).flatten(2)

    class Residual(nn.Module):
        def __init__(self, layers, shared=False):
            super().__init__()
            self.layers = nn.ModuleList(layers)
            self.shared = shared

        def forward(self, x):
            if not self.shared:
                return sum(layer(x) for layer in self.layers) / len(self.layers)
            first = F.leaky_relu(x, LRELU_SLOPE)
            values = []
            for branch in self.layers:
                value = x
                for i, (a, b) in enumerate(zip(branch.convs1, branch.convs2, strict=True)):
                    z = a(first if i == 0 else F.leaky_relu(value, LRELU_SLOPE))
                    value = value + b(F.leaky_relu(z, LRELU_SLOPE))
                values.append(value)
            return sum(values) / len(values)

    class Tail(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(F.leaky_relu(x)).tanh()

    class Upsample(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(F.leaky_relu(x, LRELU_SLOPE))

    class Layout(nn.Module):
        def forward(self, x):
            return x.transpose(1, 2).contiguous()

    torch.set_num_threads(4)
    gen = load_vocoder(args.weights)
    raw = np.load(args.mel, allow_pickle=False)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []

    def save(name, net, x, y=None):
        if y is not None:
            torch.testing.assert_close(net(x), y, atol=3e-4, rtol=3e-4)
        actual = net(x)
        path = args.output / name
        path.mkdir(exist_ok=True)
        x.contiguous().numpy().astype("<f4", copy=False).tofile(path / "input.f32")
        actual.contiguous().numpy().astype("<f4", copy=False).tofile(path / "expected.f32")
        torch.onnx.export(net, (x,), str(path / "model.onnx"), input_names=["x"], output_names=["y"], opset_version=17,
                          dynamo=False)
        records.append({"name": name, "input": list(x.shape), "output": list(actual.shape)})

    with torch.no_grad():
        for width in args.frames:
            x = torch.from_numpy(raw[..., :width].copy())
            if x.shape[-1] != width:
                raise ValueError("Need a real Mel fixture that covers the widest exported graph")
            value = gen.conv_pre(x)
            save(f"{width}-pre", gen.conv_pre, x)
            for i, up in enumerate(gen.ups):
                out = Upsample(up)(value)
                save(f"{width}-up{i}", Upsample(up), value)
                if i in (0, 4):
                    save(f"{width}-poly{i}", Upsample(Polyphase(up)), value, out)
                branches = list(gen.resblocks[i*gen.num_kernels:(i+1)*gen.num_kernels])
                residual = Residual(branches)
                value = residual(out)
                save(f"{width}-res{i}", residual, out)
                if i in (0, 4):
                    save(f"{width}-shared{i}", Residual(branches, True), out, value)
            save(f"{width}-post", Tail(gen.conv_post), value)
            save(f"{width}-layout", Layout(), value)
            save(f"{width}-activation", nn.LeakyReLU(negative_slope=LRELU_SLOPE), value)
            # Local activation equality checks alone cannot cover seams. Verify a whole-graph prediction too.
            if width == 136:
                original = gen.ups[0]
                reference = gen(x)
                gen.ups[0] = Polyphase(original)
                save(f"{width}-full-poly0", gen, x, reference)
                gen.ups[0] = original
        x = torch.from_numpy(raw[..., :200].copy())
        save("200-full", gen, x)
    degrees = [stage.stride[0] for stage in gen.ups]
    radii = []
    for offset in range(int(np.prod(degrees))):
        left, right = offset - 3, offset + 3
        for up in reversed(gen.ups):
            stride, pad, size = up.stride[0], up.padding[0], up.kernel_size[0]
            # Longest residual branch: kernel 11, [1,3,5] then three dilation-1 convolutions.
            left, right = left - 60, right + 60
            left, right = -(-(left + pad - (size - 1)) // stride), (right + pad) // stride
        radii.append((3-left, right+3))
    (args.output / "manifest.json").write_text(json.dumps({"graphs": records, "input_halo_frames": np.max(radii, axis=0).tolist()}, indent=2))
    print(f"Exported {len(records)} probes", flush=True)


def measure(args):
    import ctypes as ct

    lib = ct.CDLL(str(args.lib))
    ctx, ptr, size = ct.c_uint64, ct.c_void_p, ct.c_uint32
    lib.probe_open.argtypes = (ct.c_char_p, ct.POINTER(ctx), ct.POINTER(size), ct.POINTER(size))
    lib.probe_run.argtypes = (ctx, ptr, size, ptr, size, ptr)
    lib.probe_close.argtypes = (ctx,)
    manifest = json.loads((args.root / "manifest.json").read_text())
    rows = []
    for item in manifest["graphs"]:
        root = args.root / item["name"]
        if not (root / "model.rknn").exists():
            rows.append(dict(item, status="not_compiled"))
            continue
        x, expected = (np.fromfile(root / filename, dtype="<f4") for filename in ("input.f32", "expected.f32"))
        actual = np.empty_like(expected)
        times, stages = [], []
        status, handle, count_in, count_out = None, ctx(), size(), size()
        stamp = perf_counter()
        status = lib.probe_open(bytes(root / "model.rknn"), ct.byref(handle), ct.byref(count_in), ct.byref(count_out))
        load_ms = (perf_counter() - stamp) * 1000
        try:
            if not status and (count_in.value != x.size or count_out.value != expected.size):
                status = -998
            if not status:
                for i in range(args.repeats + 1):
                    clock = (ct.c_double * 4)()
                    stamp = perf_counter()
                    status = lib.probe_run(handle, x.ctypes.data, x.size, actual.ctypes.data, actual.size, clock)
                    if status:
                        break
                    if i:
                        times.append(1000 * (perf_counter() - stamp))
                        stages.append(list(clock))
        finally:
            if handle.value:
                lib.probe_close(handle)
        row = dict(item, status=status, load_ms=load_ms)
        if times and np.isfinite(actual).all():
            delta = actual.astype(np.float64) - expected
            row.update(median_ms=median(times), samples_ms=times,
                       stages_ms=dict(zip(("submit", "run", "readback", "copy_release"), np.median(stages, axis=0).tolist())),
                       rmse=float(np.sqrt(np.mean(delta**2))), max_abs=float(np.max(np.abs(delta))),
                       relative_rmse=float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-12)))
            if item["name"].endswith("-full") or "full-poly" in item["name"]:
                actual.tofile(root / "board.f32")
        elif times:
            row["status"] = "nonfinite"
        rows.append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps({**manifest, "probes": rows}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    exp, board = commands.add_parser("export"), commands.add_parser("board")
    for name in ("weights", "mel", "output"):
        exp.add_argument(f"--{name}", required=True, type=Path)
    exp.add_argument("--frames", type=int, nargs="+", default=[136, 408])
    for name in ("root", "lib", "output"):
        board.add_argument(f"--{name}", required=True, type=Path)
    board.add_argument("--repeats", type=int, default=5)
    exp.set_defaults(run=packed_graphs)
    board.set_defaults(run=measure)
    args = cli.parse_args()
    args.run(args)
