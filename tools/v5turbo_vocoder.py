"""Export, compile, and compare the V5 vocoder using a saved FP32 baseline."""

import argparse
import json
import os
import sys
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "GPT_SoVITS/pretrained_models/gsv-v5-pretrained"


def read_fixture(path):
    with np.load(path, allow_pickle=False) as fixture:
        mel, waveform, sample_rate = fixture["vocoder_mel"], fixture["waveform"], fixture["sample_rate"].item()
    if mel.dtype != np.float32 or waveform.dtype != np.float32 or sample_rate != 48000:
        raise ValueError("Use a 48 kHz FP32 fixture from v5turbo_baseline.py")
    if mel.ndim != 3 or mel.shape[:2] != (1, 100) or not mel.shape[-1]:
        raise ValueError(f"Expected [1, 100, T] Mel input, got {mel.shape}")
    if waveform.shape != (1, 1, mel.shape[-1] * 480):
        raise ValueError(f"Unexpected reference waveform shape {waveform.shape}")
    if not np.isfinite(mel).all() or not np.isfinite(waveform).all():
        raise ValueError("Fixture contains non-finite values")
    return mel, waveform


def compare(actual, reference):
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise RuntimeError(f"Expected a finite tensor of shape {reference.shape}, got {actual.shape}")
    delta = actual.astype(np.float64) - reference
    rmse = float(np.sqrt(np.mean(delta**2)))
    reference_rms = float(np.sqrt(np.mean(np.square(reference, dtype=np.float64))))
    return {
        "max_abs": float(np.max(np.abs(delta))),
        "rmse": rmse,
        "reference_rms": reference_rms,
        "relative_rmse": rmse / reference_rms if reference_rms else None,
    }


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def export(args):
    import onnx
    import onnxruntime as ort
    import torch

    sys.path.insert(0, str(ROOT))
    from tools.v5turbo_baseline import load_vocoder

    torch.set_num_threads(args.threads)
    if args.frames:
        mel = np.random.default_rng(876).uniform(-9, -2, (1, 100, args.frames)).astype(np.float32)
    else:
        mel, reference = read_fixture(args.fixture)
    vocoder = load_vocoder(args.weights_dir)
    input_tensor = torch.from_numpy(mel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch_output = vocoder(input_tensor).numpy()
        if args.frames:
            args.fixture = args.output.with_suffix(".npz")
            np.savez(args.fixture, vocoder_mel=mel, waveform=torch_output, sample_rate=48000)
            reference = torch_output
        torch.onnx.export(
            vocoder, (input_tensor,), str(args.output), input_names=["mel"], output_names=["pcm"],
            opset_version=17, dynamo=False,
        )

    graph = onnx.load(args.output)
    onnx.checker.check_model(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(str(args.output), sess_options=options, providers=["CPUExecutionProvider"])
    onnx_output = session.run(["pcm"], {"mel": mel})[0]
    report = {
        "fixture": str(args.fixture),
        "input_shape": list(mel.shape),
        "output_shape": list(reference.shape),
        "sample_rate": 48000,
        "opset": 17,
        "pytorch_cpu_vs_fixture": compare(torch_output, reference),
        "onnx_cpu_vs_fixture": compare(onnx_output, reference),
        "onnx_cpu_vs_pytorch_cpu": compare(onnx_output, torch_output),
        "versions": {"torch": str(torch.__version__), "onnx": onnx.__version__, "onnxruntime": ort.__version__},
    }
    save_report(args.output.with_suffix(".export.json"), report)
    np.testing.assert_allclose(onnx_output, torch_output, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(torch_output, reference, atol=1e-4, rtol=1e-4)


def check_status(action, status):
    if status != 0:
        raise RuntimeError(f"{action} failed with status {status}")


def infer(runtime, mel):
    outputs = runtime.inference(inputs=[mel], data_format=["nchw"])
    if outputs is None or len(outputs) != 1:
        raise RuntimeError("Expected one RKNN vocoder output")
    return outputs[0]


def compile_rknn_model(source, output, log, verify=None, optimization_level=3, dynamic_input=None):
    from rknn.api import RKNN

    source = source.resolve()
    output = output.resolve()
    log = log.resolve() if log else None
    output.parent.mkdir(parents=True, exist_ok=True)
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
    # Verbose builds can write intermediate ONNX graphs to the working directory.
    with TemporaryDirectory(prefix="v5turbo-rknn-") as work_dir, ExitStack() as cleanup:
        cleanup.callback(os.chdir, Path.cwd())
        os.chdir(work_dir)
        runtime = RKNN(verbose=bool(log), verbose_file=str(log) if log else None)
        cleanup.callback(runtime.release)
        options = {} if dynamic_input is None else {"dynamic_input": dynamic_input}
        check_status("RKNN config", runtime.config(target_platform="rk3588", optimization_level=optimization_level, **options))
        check_status("ONNX load", runtime.load_onnx(model=str(source)))
        check_status("FP16 RKNN build", runtime.build(do_quantization=False))
        check_status("RKNN export", runtime.export_rknn(str(output)))
        report = {
            "target": "rk3588",
            "precision": "fp16",
            "toolkit": version("rknn-toolkit2"),
            "optimization_level": optimization_level,
            "rknn_bytes": output.stat().st_size,
        }
        if dynamic_input is not None:
            report["dynamic_input"] = dynamic_input
        if verify is not None:
            check_status("RKNN simulator initialization", runtime.init_runtime())
            report.update(verify(runtime))
        save_report(output.with_suffix(".compile.json"), report)


def compile_rknn(args):
    if not args.fixture:
        dynamic_input = json.loads(args.dynamic_input.read_text()) if args.dynamic_input else None
        compile_rknn_model(args.onnx, args.output, args.log, optimization_level=args.optimization_level, dynamic_input=dynamic_input)
        return
    if args.dynamic_input:
        raise ValueError("--dynamic-input uses the raw graph compilation path")
    mel, reference = read_fixture(args.fixture)

    def verify(runtime):
        return {
            "simulator_vs_fixture": compare(infer(runtime, mel), reference),
            "input_shape": list(mel.shape),
            "output_shape": list(reference.shape),
        }

    compile_rknn_model(args.onnx, args.output, args.log, verify, optimization_level=args.optimization_level)


def verify_board(args):
    from rknnlite.api import RKNNLite

    mel, reference = read_fixture(args.fixture)
    runtime = RKNNLite()
    try:
        check_status("RKNN load", runtime.load_rknn(str(args.rknn)))
        check_status("Board runtime initialization", runtime.init_runtime())
        waveform = infer(runtime, mel)
        errors = compare(waveform, reference)
        latencies = []
        for _ in range(args.repeats):
            start = perf_counter()
            infer(runtime, mel)
            latencies.append((perf_counter() - start) * 1000)
        save_report(args.report, {
            "backend": "board",
            "input_shape": list(mel.shape),
            "waveform_shape": list(waveform.shape),
            "board_vs_fixture": errors,
            "latency_ms": {"p50": float(np.median(latencies)), "p95": float(np.percentile(latencies, 95)), "samples": latencies},
        })
    finally:
        runtime.release()


def export_raw_fixture(args):
    mel, waveform = read_fixture(args.fixture)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mel.astype("<f4", copy=False).tofile(args.output_dir / "mel.f32")
    waveform.astype("<f4", copy=False).tofile(args.output_dir / "reference-pcm.f32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    onnx = commands.add_parser("export", help="Export a fixed-shape FP32 ONNX and verify it on CPU")
    source = onnx.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", type=Path)
    source.add_argument("--frames", type=int, choices=(128, 136, 140, 200, 408, 452, 460),
                        help="Generate a deterministic FP32 fixture from the base vocoder")
    onnx.add_argument("--weights-dir", type=Path, default=WEIGHTS_DIR)
    onnx.add_argument("--output", type=Path, required=True)
    onnx.add_argument("--threads", type=int, default=2)
    onnx.set_defaults(run=export)

    rknn = commands.add_parser("compile", help="Build a fixed-shape FP16 model for RK3588")
    rknn.add_argument("--onnx", type=Path, required=True)
    rknn.add_argument("--optimization-level", type=int, choices=range(4), default=3)
    rknn.add_argument("--output", type=Path, required=True)
    rknn.add_argument("--fixture", type=Path, help="Also compare the compiler's PC simulator with this fixture")
    rknn.add_argument("--log", type=Path, help="Write the verbose compiler log to this path")
    rknn.add_argument("--dynamic-input", type=Path, help="JSON array of RKNN input shape sets")
    rknn.set_defaults(run=compile_rknn)

    board = commands.add_parser("board", help="Verify and time the compiled model on the RK3588")
    board.add_argument("--rknn", type=Path, required=True)
    board.add_argument("--fixture", type=Path, required=True)
    board.add_argument("--report", type=Path, default=Path("vocoder-board.json"))
    board.add_argument("--repeats", type=int, default=10)
    board.set_defaults(run=verify_board)

    raw = commands.add_parser("raw-fixture", help="Prepare a fixture for the RKNN C board runner")
    raw.add_argument("--fixture", type=Path, required=True)
    raw.add_argument("--output-dir", type=Path, required=True)
    raw.set_defaults(run=export_raw_fixture)

    args = parser.parse_args()
    if getattr(args, "threads", 1) < 1 or getattr(args, "repeats", 1) < 1:
        parser.error("--threads and --repeats must be at least 1")
    args.run(args)


if __name__ == "__main__":
    main()
