"""Distill Japanese S1 labels and extract optional phone duration pseudo-labels."""

import argparse
import bz2
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import torch


DEMO = {
    "short": "ここから始めましょう。",
    "long": "準備ができたら、窓を開けて、外の空気を吸いましょう。",
    "new": "雨が止んだら、駅まで歩いていきます。",
}
MAX_PHONES = 128
MAX_CODES = 127


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    with pending.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    pending.replace(path)


def load_texts(path):
    punctuation = re.compile(r"^[ぁ-ゖァ-ヺ㐀-鿿々〆ヵヶー、。！？?!]+$")
    with bz2.open(path, "rt", encoding="utf-8") as source:
        for line in source:
            item = line.rstrip("\n").split("\t")
            if len(item) != 6 or item[1] != "jpn" or item[3] == r"\N":
                continue
            sentence = unicodedata.normalize("NFKC", item[2].strip())
            if 7 <= len(sentence) <= 48 and punctuation.fullmatch(sentence):
                yield {"id": item[0], "text": sentence, "author": item[3]}


@torch.inference_mode()
def distill(args):
    from v5turbo_reference import load_s1, phonemes

    if args.train < 1 or args.valid < 1 or args.batch < 1:
        raise ValueError("Training size, validation size and batch size must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    teacher, _ = load_s1(args.teacher)
    teacher.to(device=device, dtype=torch.float16 if device.type == "cuda" else torch.float32)
    with np.load(args.reference, allow_pickle=False) as ref:
        ref_phones = torch.from_numpy(ref["reference_phones"].reshape(-1))
        prompt = torch.from_numpy(ref["reference_tokens"].reshape(1, -1)).to(device)
    if args.manifest:
        selected = read_jsonl(args.manifest)
        if not selected or len({row["id"] for row in selected}) != len(selected):
            raise ValueError("Expected a nonempty manifest with unique IDs")
    else:
        corpus = list(load_texts(args.texts))
        random.Random(args.seed).shuffle(corpus)
        seen = set()
        selected = []
        for label, sentence in DEMO.items():
            phones = tuple(phonemes(sentence).flatten().tolist())
            seen.add(phones)
            selected.append({"id": label, "text": sentence, "phones": list(phones), "split": "demo"})
        for row in corpus:
            phones = tuple(phonemes(row["text"]).flatten().tolist())
            if not 3 <= len(phones) <= MAX_PHONES or phones in seen:
                continue
            split = "valid" if len(selected) - len(DEMO) < args.valid else "train"
            seen.add(phones)
            selected.append({**row, "phones": list(phones), "split": split})
            if len(selected) == args.train + args.valid + len(DEMO):
                break
        if len(selected) != args.train + args.valid + len(DEMO):
            raise ValueError("Insufficient distinct input texts")
    selected.sort(key=lambda row: len(row["phones"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = {row["id"]: row for row in read_jsonl(args.output)} if args.output.exists() else {}
    selected_ids = {row["id"]: row for row in selected}
    if any(row["phones"] != selected_ids[key]["phones"] or row["split"] != selected_ids[key]["split"]
           for key, row in existing.items() if key in selected_ids) or set(existing) - set(selected_ids):
        raise ValueError("Existing output belongs to a different corpus selection")
    pending = [row for row in selected if row["id"] not in existing]
    print(f"Labeling {len(pending)} texts with the frozen S1 teacher", flush=True)
    with args.output.open("a", encoding="utf-8") as out:
        for start in range(0, len(pending), args.batch):
            rows = pending[start:start + args.batch]
            phones = [torch.cat((ref_phones, torch.tensor(row["phones"]))).to(device) for row in rows]
            lengths = torch.tensor([x.numel() for x in phones], device=device)
            bert = [torch.zeros((1024, x.numel()), device=device, dtype=teacher.bert_proj.weight.dtype) for x in phones]
            outputs, counts = teacher.infer_panel_batch_infer(
                phones, lengths, prompt.repeat(len(rows), 1), bert, top_k=1, top_p=1,
                temperature=1.0, early_stop_num=MAX_CODES,
            )
            for row, codes, count in zip(rows, outputs, counts, strict=True):
                if codes is None or len(codes) - prompt.shape[-1] != count:
                    raise ValueError(f"Invalid teacher output for {row['id']}")
                tail = codes[prompt.shape[-1]:].tolist()
                if not tail or max(tail) >= teacher.EOS:
                    raise ValueError(f"Teacher code out of range for {row['id']}")
                out.write(json.dumps({**row, "codes": tail, "hit_limit": count >= MAX_CODES}, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Labels {min(start + args.batch, len(pending))}/{len(pending)}", flush=True)
    status = Counter(row["split"] for row in read_jsonl(args.output) if not row["hit_limit"])
    print(dict(status), flush=True)


def monotone_durations(attention, codes, phones):
    """Find a stay/advance path at 50 Hz, then count VQ slots at 25 Hz."""
    frames = 2 * codes
    if phones > frames:
        index = np.arange(codes) * phones // codes
        return np.bincount(index, minlength=phones).tolist()
    time = (np.arange(frames) + 0.5) / frames
    position = (np.arange(phones) + 0.5) / phones
    score = np.log(np.maximum(attention[:frames, :phones], 1e-8))
    score -= ((time[:, None] - position[None, :]) / 0.16) ** 2 * 0.5
    previous = np.full(phones, -np.inf)
    previous[0] = score[0, 0]
    advances = np.zeros((frames, phones), dtype=bool)
    for frame in range(1, frames):
        advance = np.r_[-np.inf, previous[:-1]]
        advances[frame] = advance > previous
        previous = np.maximum(advance, previous) + score[frame]
    alignment = np.empty(frames, dtype=np.int64)
    phone = phones - 1
    for frame in range(frames - 1, -1, -1):
        alignment[frame] = phone
        phone -= int(advances[frame, phone])
    return np.bincount(alignment[::2], minlength=phones).tolist()


@torch.inference_mode()
def align(args):
    from v5turbo_baseline import load_sovits
    from torch.nn.utils.rnn import pad_sequence

    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.batch < 1:
        raise ValueError("Alignment batch size must be positive")
    model = load_sovits(args.weights, device, torch.float32)
    encoder = model.enc_p
    rows = [row for row in read_jsonl(args.input) if not row["hit_limit"]]
    rows.sort(key=lambda row: len(row["codes"]))
    for start in range(0, len(rows), args.batch):
        batch = rows[start:start + args.batch]
        codes = pad_sequence([torch.tensor(row["codes"]) for row in batch], batch_first=True).to(device)
        phones = pad_sequence([torch.tensor(row["phones"]) for row in batch], batch_first=True).to(device)
        code_lengths = torch.tensor([2 * len(row["codes"]) for row in batch], device=device)
        phone_lengths = torch.tensor([len(row["phones"]) for row in batch], device=device)
        quantized = model.quantizer.decode(codes[None]).repeat_interleave(2, dim=-1)
        y_mask = (torch.arange(quantized.shape[-1], device=device) < code_lengths[:, None])[:, None]
        p_mask = (torch.arange(phones.shape[-1], device=device) < phone_lengths[:, None])[:, None]
        acoustic = encoder.encoder_ssl(encoder.ssl_proj(quantized * y_mask) * y_mask, y_mask.float())
        text = encoder.encoder_text(encoder.text_embedding(phones).transpose(1, 2) * p_mask, p_mask.float())
        encoder.mrte(acoustic, y_mask.float(), text, p_mask.float(), ge=None)
        attention = encoder.mrte.cross_attention.attn.mean(dim=1).cpu().numpy()
        for row, matrix in zip(batch, attention, strict=True):
            row["durations"] = monotone_durations(matrix, len(row["codes"]), len(row["phones"]))
        if start % (args.batch * 20) == 0:
            print(f"Aligned {min(start + args.batch, len(rows))}/{len(rows)}", flush=True)
    write_jsonl(args.output, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    teacher = commands.add_parser("distill")
    for name in ("teacher", "reference", "output"):
        teacher.add_argument(f"--{name}", type=Path, required=True)
    source = teacher.add_mutually_exclusive_group(required=True)
    source.add_argument("--texts", type=Path)
    source.add_argument("--manifest", type=Path, help="Distill the exact IDs and phones from a JSONL manifest")
    teacher.add_argument("--train", type=int, default=4096)
    teacher.add_argument("--valid", type=int, default=64)
    teacher.add_argument("--batch", type=int, default=32)
    teacher.add_argument("--seed", type=int, default=876)
    teacher.add_argument("--device", default="cuda")
    teacher.set_defaults(run=distill)
    duration = commands.add_parser("align")
    for name in ("input", "weights", "output"):
        duration.add_argument(f"--{name}", type=Path, required=True)
    duration.add_argument("--batch", type=int, default=32)
    duration.add_argument("--device", default="cuda")
    duration.set_defaults(run=align)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
