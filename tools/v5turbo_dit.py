"""Export and replay a fixed-length V5 Turbo DiT step on ONNX and RKNN."""

import argparse
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.v5turbo_vocoder import WEIGHTS_DIR, compare, compile_rknn_model, save_report


INPUTS = ("x", "condition", "time_embedding")
STEPS = 4


def evaluate(step, prepared):
    reference_frames = prepared["reference_frames"].item()
    x = prepared["x"][0].copy()
    errors = []
    for index in range(STEPS):
        args = (prepared["condition"], prepared["time_embedding"][index : index + 1])
        expected_v = prepared["velocity"][index]
        recorded_v = step(prepared["x"][index], *args)
        v = step(x, *args)
        errors.append({
            "t": index / STEPS,
            "velocity_fixed_input": compare(recorded_v, expected_v),
            "velocity_replayed": compare(v, expected_v),
        })
        x += v / STEPS
        x[..., :reference_frames] = 0
    return {"steps": errors, "target_mel": compare(x[..., reference_frames:], prepared["target_mel"])}


def export(args):
    import onnx
    import onnxruntime as ort
    import torch
    from torch import nn
    from torch.nn import functional as F

    from tools.v5turbo_baseline import load_sovits

    class DiTStep(nn.Module):
        def __init__(self, dit, freqs):
            super().__init__()
            self.dit = dit
            self.mel_channels = dit.proj_out.out_features
            self.register_buffer("rotary_frequencies", freqs)

        def input_state(self, x, condition):
            projection = self.dit.input_embed.proj
            h = F.linear(x.transpose(1, 2), projection.weight[:, :self.mel_channels]) + condition
            return h + self.dit.input_embed.conv_pos_embed(h)

        def forward(self, x, condition, time_embedding):
            # Every frame in this export is valid, so the attention mask is all true.
            h = self.input_state(x, condition)
            h = self.dit.run_blocks(h, time_embedding, None, (self.rotary_frequencies, 1.0))
            return self.dit.head(h, time_embedding).transpose(2, 1)

    class FoldedDiTStep(DiTStep):
        def forward(self, x, condition, time_embedding):
            h = self.input_state(x, condition)
            rope = (self.rotary_frequencies, 1.0)
            for i, block in enumerate(self.dit.transformer_blocks):
                shift, scale, gate, shift_ff, scale_ff, gate_ff = time_embedding[:, 6*i : 6*i+6].unbind(dim=1)
                norm = block.attn_norm.norm(h) * (1 + scale[:, None]) + shift[:, None]
                h = h + gate[:, None] * block.attn(norm, rope=rope)
                norm = block.ff_norm(h) * (1 + scale_ff[:, None]) + shift_ff[:, None]
                h = h + gate_ff[:, None] * block.ff(norm)
            scale, shift = time_embedding[:, -2:].unbind(dim=1)
            h = self.dit.norm_out.norm(h) * (1 + scale[:, None]) + shift[:, None]
            return self.dit.proj_out(h).transpose(2, 1)

    class DiTPart(DiTStep):
        def __init__(self, dit, freqs, start, end):
            super().__init__(dit, freqs)
            self.start = start
            self.end = end

        def forward(self, state, *args):
            time = args[-1]
            h = state if self.start else self.input_state(state, args[0])
            h = self.dit.run_blocks(h, time, None, (self.rotary_frequencies, 1.0), self.start, self.end)
            return self.dit.head(h, time).transpose(2, 1) if self.end == self.dit.depth else h

    torch.set_num_threads(args.threads)
    model = load_sovits(args.weights_dir, torch.device("cpu"), torch.float32)
    dit = model.cfm.estimator
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.frames:
        freqs, rope_scale = dit.rotary_embed.forward_from_seq_len(args.frames)
        if rope_scale != 1.0 or dit.long_skip_connection is not None or dit.d_embed is not None:
            raise ValueError("Expected the V5 Turbo DiT configuration")
        inputs = (
            torch.zeros(1, dit.proj_out.out_features, args.frames),
            torch.zeros(1, args.frames, dit.dim),
            torch.zeros(1, dit.dim),
        )
        with torch.no_grad():
            torch.onnx.export(
                DiTStep(dit, freqs).eval(), inputs, str(args.output), input_names=list(INPUTS),
                output_names=["velocity"], opset_version=17, dynamo=False,
            )
        onnx.checker.check_model(str(args.output))
        save_report(args.output.with_suffix(".export.json"), {
            "frames": args.frames, "steps": STEPS, "layers": dit.depth, "input_names": list(INPUTS),
        })
        return
    with np.load(args.fixture, allow_pickle=False) as source, torch.no_grad():
        if source["chunk_count"].item() != 1 or source["steps"].item() != STEPS:
            raise ValueError("Use a single chunk V5 Turbo fixture with four steps")
        x = np.stack([source[f"chunk_0_step_{i}_x"] for i in range(STEPS)])
        velocity = np.stack([source[f"chunk_0_step_{i}_v"] for i in range(STEPS)])
        lengths = torch.from_numpy(source["chunk_0_lengths"])
        if x.dtype != np.float32 or lengths.tolist() != [x.shape[-1]]:
            raise ValueError("Use an FP32 fixture with no padding")
        prompt = torch.from_numpy(source["chunk_0_prompt_x"])
        mu = torch.from_numpy(source["chunk_0_mu"])
        times = torch.from_numpy(np.concatenate([source[f"chunk_0_step_{i}_t"] for i in range(STEPS)]))
        reference_frames = source["reference_mel"].shape[-1]
        cache = dit.prepare_static_cache(prompt, lengths, mu)
        freqs, rope_scale = cache["rope"]
        if rope_scale != 1.0 or dit.long_skip_connection is not None or dit.d_embed is not None:
            raise ValueError("Expected the V5 Turbo DiT configuration")
        time = dit.time_embed(times)
        model = DiTStep(dit, freqs).eval()
        if args.fold_time:
            modulators = [block.attn_norm for block in dit.transformer_blocks] + [dit.norm_out]
            time = torch.cat([layer.linear(layer.silu(time)).reshape(STEPS, -1, dit.dim) for layer in modulators], dim=1)
            model = FoldedDiTStep(dit, freqs).eval()
        prepared = {
            "x": x,
            "velocity": velocity,
            "target_mel": source["target_mel"],
            "reference_frames": np.array(reference_frames),
            "condition": cache["condition"].numpy(),
            "time_embedding": time.numpy(),
        }
        export_inputs = tuple(torch.from_numpy(array) for array in (x[0], prepared["condition"], prepared["time_embedding"][:1]))
        paths = []
        if args.blocks_per_part:
            h = export_inputs[0]
            for start in range(0, dit.depth, args.blocks_per_part):
                end = min(start + args.blocks_per_part, dit.depth)
                part = DiTPart(dit, freqs, start, end).eval()
                tensors = (h, export_inputs[2]) if start else export_inputs
                names = ("hidden", "time_embedding") if start else INPUTS
                path = args.output.with_name(f"{args.output.stem}-part-{len(paths)}.onnx")
                torch.onnx.export(
                    part, tensors, str(path), input_names=list(names),
                    output_names=["velocity" if end == dit.depth else "next_hidden"], opset_version=17, dynamo=False,
                )
                h = part(*tensors)
                paths.append(path)
        else:
            torch.onnx.export(
                model, export_inputs, str(args.output), input_names=list(INPUTS), output_names=["velocity"],
                opset_version=17, dynamo=False,
            )
            paths.append(args.output)

        def torch_step(*inputs):
            return model(*(torch.from_numpy(tensor) for tensor in inputs)).numpy()

        torch_report = evaluate(torch_step, prepared)

    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    sessions = []
    for path in paths:
        onnx.checker.check_model(str(path))
        sessions.append(ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"]))

    def onnx_step(x, condition, time):
        h = sessions[0].run(None, dict(zip(INPUTS, (x, condition, time))))[0]
        for session in sessions[1:]:
            h = session.run(None, {"hidden": h, "time_embedding": time})[0]
        return h

    onnx_report = evaluate(onnx_step, prepared)
    for i in range(STEPS):
        inputs = (x[i], prepared["condition"], prepared["time_embedding"][i : i + 1])
        with torch.no_grad():
            np.testing.assert_allclose(onnx_step(*inputs), torch_step(*inputs), rtol=2e-3, atol=2e-4)

    np.savez(args.output.with_suffix(".inputs.npz"), **prepared)
    save_report(args.output.with_suffix(".export.json"), {
        "fixture": str(args.fixture), "frames": x.shape[-1], "reference_frames": reference_frames,
        "folded_time_modulation": args.fold_time,
        "onnx_files": [str(path) for path in paths],
        "input_shapes": {name: list(tensor.shape) for name, tensor in zip(INPUTS, export_inputs)},
        "output_shape": list(x[0].shape), "pytorch_cpu_vs_fixture": torch_report, "onnx_cpu_vs_fixture": onnx_report,
    })


def compile_rknn(args):
    if args.simulate:
        with np.load(args.inputs, allow_pickle=False) as inputs:
            prepared = dict(inputs)

        def verify(runtime):
            def step(*values):
                outputs = runtime.inference(inputs=list(values), data_format=["nchw"] * len(values))
                if outputs is None or len(outputs) != 1:
                    raise RuntimeError("Expected one velocity tensor from RKNN")
                return outputs[0]

            return {"simulator_vs_fixture": evaluate(step, prepared)}
    else:
        verify = None
    compile_rknn_model(args.onnx, args.output, args.log, verify, optimization_level=args.optimization_level)


def export_block(args):
    import onnx
    import torch
    from torch import nn

    from tools.v5turbo_baseline import load_sovits

    class Block(nn.Module):
        def __init__(self, block, freqs):
            super().__init__()
            self.block = block
            self.register_buffer("frequencies", freqs)

        def forward(self, hidden, time_embedding):
            return self.block(hidden, time_embedding, rope=(self.frequencies, 1.0))

    torch.set_num_threads(args.threads)
    dit = load_sovits(args.weights_dir, torch.device("cpu"), torch.float32).cfm.estimator
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with np.load(args.fixture, allow_pickle=False) as source, torch.no_grad():
        x, prompt, lengths, t, mu = (
            torch.from_numpy(source[f"chunk_0_{key}"])
            for key in ("step_0_x", "prompt_x", "lengths", "step_0_t", "mu")
        )
        if lengths.tolist() != [x.shape[-1]] or x.dtype != torch.float32:
            raise ValueError("The block probe requires unpadded FP32 input")
        cache = dit.prepare_static_cache(prompt, lengths, mu)
        hidden, time, mask, rope, _, _ = dit.trunk(x, prompt, lengths, t, text0=mu, static_cache=cache)
        module = Block(dit.transformer_blocks[0], rope[0]).eval()
        output = dit.transformer_blocks[0](hidden, time, mask=mask, rope=rope)
        torch.testing.assert_close(module(hidden, time), output, atol=2e-5, rtol=2e-4)
        torch.onnx.export(
            module, (hidden, time), str(args.output), input_names=["hidden", "time_embedding"],
            output_names=["next_hidden"], opset_version=17, dynamo=False,
        )
        np.savez(args.output.with_suffix(".inputs.npz"), hidden=hidden.numpy(), time_embedding=time.numpy(), expected=output.numpy())
    onnx.checker.check_model(str(args.output))


def raw_fixture(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with np.load(args.inputs, allow_pickle=False) as fixture:
        keys = ("hidden", "time_embedding", "expected") if "hidden" in fixture else (
            "x", "condition", "time_embedding", "velocity", "target_mel"
        )
        for key in keys:
            fixture[key].astype("<f4", copy=False).tofile(args.output_dir / f"{key}.f32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    export_options = argparse.ArgumentParser(add_help=False)
    export_options.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    export_options.add_argument("--output", type=Path, required=True)
    export_options.add_argument("--threads", type=int, default=4)
    onnx = commands.add_parser("export", parents=[export_options])
    source = onnx.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path)
    source.add_argument("--frames", type=int, choices=(256, 384, 512),
                        help="Export a full-step static graph without replaying a fixture")
    onnx.add_argument("--fold-time", action="store_true", help="Precompute the four steps' AdaLN parameters")
    onnx.add_argument("--blocks-per-part", type=int, choices=range(1, 22))
    onnx.set_defaults(run=export)
    block = commands.add_parser("probe-block", parents=[export_options])
    block.add_argument("--fixture", type=Path, required=True)
    block.set_defaults(run=export_block)
    rknn = commands.add_parser("compile")
    rknn.add_argument("--onnx", type=Path, required=True)
    rknn.add_argument("--output", type=Path, required=True)
    rknn.add_argument("--log", type=Path)
    rknn.add_argument("--inputs", type=Path)
    rknn.add_argument("--optimization-level", type=int, choices=range(4), default=3)
    rknn.add_argument("--simulate", action="store_true")
    rknn.set_defaults(run=compile_rknn)
    raw = commands.add_parser("raw-fixture")
    raw.add_argument("--inputs", type=Path, required=True)
    raw.add_argument("--output-dir", type=Path, required=True)
    raw.set_defaults(run=raw_fixture)
    args = parser.parse_args()
    if getattr(args, "simulate", False) and not args.inputs:
        parser.error("--simulate requires --inputs")
    if getattr(args, "fold_time", False) and args.blocks_per_part:
        parser.error("--fold-time and --blocks-per-part are separate experiments")
    if getattr(args, "frames", None) and (args.fold_time or args.blocks_per_part):
        parser.error("--frames exports the full, unfolded DiT step")
    args.run(args)


if __name__ == "__main__":
    main()
