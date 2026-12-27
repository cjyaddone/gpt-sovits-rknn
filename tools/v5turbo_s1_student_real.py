"""Extract V5 Turbo semantic labels from the JSUT basic5000 recordings."""

import argparse
import io
import json
import random
import wave
import zipfile
from pathlib import Path

import numpy as np
import torch

from v5turbo_s1_student_data import MAX_CODES, MAX_PHONES, read_jsonl, write_jsonl


def audio(archive, member):
    with wave.open(io.BytesIO(archive.read(member)), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError(f"Expected PCM16 in {member}")
        pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        pcm = pcm.reshape(-1, source.getnchannels()).mean(axis=1).astype(np.float32) / 32768
        return pcm, source.getframerate()


@torch.inference_mode()
def extract(args):
    from transformers import HubertModel

    from v5turbo_baseline import load_sovits
    from v5turbo_integrated import reference_audio
    from v5turbo_reference import phonemes, resample

    torch.set_num_threads(4)
    device = torch.device(args.device)
    model = load_sovits(args.sovits, torch.device("cpu"), torch.float32)
    args.output.mkdir(parents=True, exist_ok=True)
    seen = {tuple(row["phones"]) for path in args.exclude for row in read_jsonl(path)}
    with zipfile.ZipFile(args.archive) as archive:
        manifest, = [name for name in archive.namelist() if name.endswith("/basic5000/transcript_utf8.txt")]
        base = manifest.rsplit("/", 1)[0]
        transcript = dict(line.split(":", 1) for line in archive.read(manifest).decode("utf-8-sig").splitlines()
                          if ":" in line)
        for prompt_id in sorted(transcript):
            pcm, rate = audio(archive, f"{base}/wav/{prompt_id}.wav")
            if 4 <= pcm.size / rate <= 8:
                break
        else:
            raise ValueError("No recording matched the 4–8 s reference window")
        args.reference_wav = args.output / "reference.wav"
        args.reference_text = args.output / "reference.txt"
        args.reference_wav.write_bytes(archive.read(f"{base}/wav/{prompt_id}.wav"))
        args.reference_text.write_text(transcript[prompt_id], encoding="utf-8")
        ref_phones, ref_codes, _ = reference_audio(args, model)
        np.savez(args.output / "reference.npz", reference_phones=ref_phones.numpy(), reference_tokens=ref_codes.numpy())
        print(f"Reference {prompt_id}, {ref_codes.numel()} semantic codes", flush=True)
        prompt = ref_codes.flatten().tolist()
        seen.add(tuple(ref_phones.flatten().tolist()))
        model.ssl_proj.to(device)
        model.quantizer.to(device)
        hubert = HubertModel.from_pretrained(args.weights / "chinese-hubert-base", local_files_only=True,
                                            dtype=torch.float32).to(device).eval()
        utterances = sorted(transcript)
        random.Random(args.seed).shuffle(utterances)
        rows = []
        for utterance in utterances:
            member = f"{base}/wav/{utterance}.wav"
            pcm, rate = audio(archive, member)
            duration = pcm.size / rate
            if not 1.0 <= duration <= 5.1 or utterance == prompt_id:
                continue
            phones = tuple(phonemes(transcript[utterance]).flatten().tolist())
            if phones in seen or not 3 <= len(phones) <= MAX_PHONES:
                continue
            speech = resample(pcm, rate, 16000).unsqueeze(0).to(device)
            features = hubert(speech).last_hidden_state.transpose(1, 2)
            codes = model.extract_latent(features).flatten().tolist()
            if not 1 <= len(codes) < MAX_CODES:
                continue
            seen.add(phones)
            rows.append({"id": utterance, "text": transcript[utterance], "phones": list(phones),
                         "codes": codes, "prompt_codes": prompt, "split": "train", "hit_limit": False,
                         "duration_s": duration, "audio_member": member})
            if len(rows) % 100 == 0:
                print(f"Extracted {len(rows)}/{args.count}", flush=True)
            if len(rows) == args.count:
                break
    if len(rows) != args.count:
        raise ValueError(f"Only {len(rows)} usable recordings")
    write_jsonl(args.output / "recorded-raw.jsonl", rows)
    (args.output / "source.json").write_text(json.dumps({
        "archive": str(args.archive), "reference_id": prompt_id,
        "source_url": "https://sites.google.com/site/shinnosuketakamichi/publication/jsut/",
        "subset": "basic5000", "count": len(rows), "seed": args.seed,
    }, indent=2) + "\n")


def pair(args):
    actual = {row["id"]: row for row in read_jsonl(args.recorded)}
    synthetic = {row["id"]: row for row in read_jsonl(args.teacher)}
    candidates = sorted(actual.keys() & synthetic.keys())
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    if len(candidates) < args.train + args.test:
        raise ValueError(f"Only {len(candidates)} paired, in-range examples")
    base = read_jsonl(args.base)
    recorded, teacher = [], []
    for index, utterance in enumerate(candidates[:args.train + args.test]):
        r, t = actual[utterance], synthetic[utterance]
        if r["phones"] != t["phones"] or r["prompt_codes"] != t["prompt_codes"]:
            raise ValueError(f"Text or prompt differs for {utterance}")
        split = "test" if index < args.test else "train"
        # Both arms group the same pairs into the same minibatches.
        batch_length = max(len(r["codes"]), len(t["codes"]))
        recorded.append({**r, "split": split, "batch_length": batch_length, "target_source": "recorded"})
        teacher.append({**t, "split": split, "batch_length": batch_length, "target_source": "teacher"})
    args.output.mkdir(parents=True, exist_ok=True)
    for label, rows in (("recorded", recorded), ("teacher", teacher)):
        write_jsonl(args.output / f"{label}-train.jsonl", base + [row for row in rows if row["split"] == "train"])
        write_jsonl(args.output / f"{label}-test.jsonl", [row for row in rows if row["split"] == "test"])
    print(f"Paired {args.train} training and {args.test} test texts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    real = commands.add_parser("extract")
    for key in ("archive", "sovits", "weights", "output"):
        real.add_argument(f"--{key}", type=Path, required=True)
    real.add_argument("--exclude", type=Path, nargs="*", default=[])
    real.add_argument("--count", type=int, default=1300)
    real.add_argument("--device", default="cuda")
    real.add_argument("--seed", type=int, default=37)
    real.set_defaults(run=extract)
    matched = commands.add_parser("pair")
    for key in ("recorded", "teacher", "base", "output"):
        matched.add_argument(f"--{key}", type=Path, required=True)
    matched.add_argument("--train", type=int, default=1000)
    matched.add_argument("--test", type=int, default=18)
    matched.add_argument("--seed", type=int, default=53)
    matched.set_defaults(run=pair)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
