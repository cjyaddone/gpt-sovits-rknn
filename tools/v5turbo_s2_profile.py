"""Profile the actual S2 conditioning call for one frozen long-speech request."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from v5turbo_baseline import load_sovits
from v5turbo_integrated import reference_audio
from v5turbo_reference import phonemes


def measure(model, codes, phones, spec, speaker, repeats):
    modules = {
        "ssl_proj": model.enc_p.ssl_proj,
        "encoder_ssl": model.enc_p.encoder_ssl,
        "phone_embedding": model.enc_p.text_embedding,
        "encoder_text": model.enc_p.encoder_text,
        "mrte": model.enc_p.mrte,
        "encoder2": model.enc_p.encoder2,
        "posterior_projection": model.enc_p.proj,
        "bridge": model.bridge,
        "wns1": model.wns1,
    }
    starts, sums = {}, defaultdict(float)

    def register(name, module):
        def before(_module, _args):
            starts[name] = perf_counter()

        def after(_module, _args, _result):
            sums[name] += (perf_counter() - starts[name]) * 1000

        return module.register_forward_pre_hook(before), module.register_forward_hook(after)

    def forward():
        return model.decode_encp(codes, phones, spec, speaker)[0]

    original_decode = model.quantizer.decode

    def timed_quantizer(*args, **kwargs):
        start = perf_counter()
        result = original_decode(*args, **kwargs)
        sums["vq_decode"] += (perf_counter() - start) * 1000
        return result

    forward()
    handles = [handle for name, module in modules.items() for handle in register(name, module)]
    runs = []
    try:
        with patch.object(model.quantizer, "decode", timed_quantizer):
            for _ in range(repeats):
                sums.clear()
                start = perf_counter()
                features = forward()
                total = (perf_counter() - start) * 1000
                runs.append({"total_ms": total, "modules_ms": dict(sums),
                             "other_ms": total - sum(sums.values())})
    finally:
        for handle in handles:
            handle.remove()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as report:
        forward()
    operators = sorted(report.key_averages(), key=lambda item: item.self_cpu_time_total, reverse=True)
    shaped = sorted(report.key_averages(group_by_input_shape=True),
                    key=lambda item: item.self_cpu_time_total, reverse=True)
    return {
        "torch": str(torch.__version__),
        "semantic_codes": codes.shape[-1],
        "phones": phones.shape[-1],
        "output_shape": list(features.shape),
        "median_total_ms": median(run["total_ms"] for run in runs),
        "module_medians_ms": {name: median(run["modules_ms"][name] for run in runs)
                              for name in runs[0]["modules_ms"]},
        "other_median_ms": median(run["other_ms"] for run in runs),
        "runs": runs,
        "operator_totals": [
            {"operator": op.key, "self_cpu_ms": op.self_cpu_time_total / 1000,
             "cpu_inclusive_ms": op.cpu_time_total / 1000, "calls": op.count}
            for op in operators[:24]
        ],
        "operator_shapes": [
            {"operator": op.key, "self_cpu_ms": op.self_cpu_time_total / 1000,
             "calls": op.count, "input_shapes": op.input_shapes}
            for op in shaped[:16]
        ],
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "reference-wav", "reference-text", "request", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one repeat is required")
    torch.set_num_threads(4)
    model = load_sovits(args.weights, torch.device("cpu"), torch.float32)
    _, _, (_, _, spec, speaker) = reference_audio(args, model)
    source = json.loads(args.request.read_text(encoding="utf-8"))
    codes = torch.tensor(source["runs"][0]["codes"], dtype=torch.long).reshape(1, 1, -1)
    phones = phonemes(source["text"])
    args.output.write_text(json.dumps(measure(model, codes, phones, spec, speaker, args.repeats), indent=2) + "\n")


if __name__ == "__main__":
    main()
