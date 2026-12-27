"""Measure Japanese ASR character errors and WavLM speaker cosine offline."""

import argparse
import json
import math
import re
import unicodedata
import wave
from pathlib import Path

import numpy as np
import pyopenjtalk
import torch
from scipy.signal import resample_poly
from torch.nn.functional import cosine_similarity
from transformers import AutoFeatureExtractor, AutoModelForAudioXVector, AutoModelForSpeechSeq2Seq, AutoProcessor

def clean(text):
    return "".join(ch for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def edit_counts(reference, hypothesis):
    # Cells are (distance, deletions, substitutions, insertions).
    row = [(i, 0, 0, i) for i in range(len(hypothesis) + 1)]
    for i, expected in enumerate(reference, 1):
        previous = row
        row = [(i, i, 0, 0)]
        for j, spoken in enumerate(hypothesis, 1):
            match = previous[j - 1]
            if expected == spoken:
                row.append(match)
                continue
            sub = (match[0] + 1, match[1], match[2] + 1, match[3])
            d, rm, change, add = previous[j]
            delete = (d + 1, rm + 1, change, add)
            d, rm, change, add = row[-1]
            insert = (d + 1, rm, change, add + 1)
            row.append(min((sub, delete, insert), key=lambda item: item[0]))
    distance, deleted, substituted, inserted = row[-1]
    return {"rate": distance / len(reference), "reference_units": len(reference),
            "deletions": deleted, "substitutions": substituted, "insertions": inserted}


def audio(path):
    with wave.open(str(path), "rb") as source:
        if source.getsampwidth() != 2:
            raise ValueError("Expected a PCM16 WAV")
        waveform = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        waveform = waveform.reshape(-1, source.getnchannels()).mean(axis=1).astype(np.float32) / 32768
        sampling_rate = source.getframerate()
    divisor = math.gcd(sampling_rate, 16000)
    return resample_poly(waveform, 16000 // divisor, sampling_rate // divisor)


def pronunciation(text):
    if not text.strip():
        return []
    return [phone for phone in pyopenjtalk.g2p(text).split() if phone not in {"pau", "sil"}]


def semantic_splits(counts, frames, target_seconds):
    positions = np.cumsum(counts, dtype=np.int64)[:-1]
    pieces = min(len(counts), max(1, math.ceil(frames / (16000 * target_seconds))))
    if pieces == 1:
        return []
    selected = []
    earliest = 0
    for section in range(1, pieces):
        latest = len(positions) - (pieces - section) + 1
        ideal = sum(counts) * section / pieces
        index = earliest + int(np.argmin(abs(positions[earliest:latest] - ideal)))
        selected.append(round(frames * int(positions[index]) / sum(counts)))
        earliest = index + 1
    return selected


def asr_flags(text, reached_limit):
    spoken = clean(text)
    flags = []
    if re.search(r"([^\w\s])\1{7,}", text):
        flags.append("repeated_symbol")
    if re.search(r"(.{2,10})\1{4,}", spoken):
        flags.append("repeated_text")
    if reached_limit:
        flags.append("token_limit")
    if not spoken:
        flags.append("empty_text")
    return flags


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--whisper", type=Path, required=True)
    parser.add_argument("--wavlm", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--anchor-case", help="Also compare each embedding with this case on the same backend and seed")
    parser.add_argument("--asr-semantic-halves", action="store_true",
                        help="Transcribe two independent halves separated at a recorded middle S1 phrase boundary")
    parser.add_argument("--asr-target-seconds", type=float,
                        help="Choose semantic phrase boundaries near equally spaced cuts at this target duration")
    args = parser.parse_args()
    if args.asr_target_seconds is not None and (args.asr_semantic_halves or not 2 <= args.asr_target_seconds <= 15):
        parser.error("Use a single segmentation policy with target seconds from 2 to 15")
    device = torch.device(args.device)
    processor = AutoProcessor.from_pretrained(args.whisper, local_files_only=True)
    whisper = AutoModelForSpeechSeq2Seq.from_pretrained(args.whisper, local_files_only=True).to(device).eval()
    extractor = AutoFeatureExtractor.from_pretrained(args.wavlm, local_files_only=True)
    speaker = AutoModelForAudioXVector.from_pretrained(args.wavlm, local_files_only=True).to(device).eval()

    def vector(waveform):
        batch = extractor(waveform, sampling_rate=16000, return_tensors="pt").to(device)
        return speaker(**batch).embeddings

    def transcribe(waveform):
        batch = processor(waveform, sampling_rate=16000, return_tensors="pt", return_attention_mask=True).to(device)
        tokens = whisper.generate(input_features=batch.input_features, attention_mask=batch.attention_mask,
                                  language="ja", task="transcribe", do_sample=False, max_new_tokens=128)
        text = processor.batch_decode(tokens, skip_special_tokens=True)[0]
        return text, asr_flags(text, tokens.shape[-1] >= 128)

    ref_vector = vector(audio(args.reference))
    results, embeddings = [], {}
    for path in sorted(args.runs.glob("*-*/seed-*.wav")):
        label, backend = path.parent.name.split("-", 1)
        target = json.loads((path.parent / "report.json").read_text())["text"]
        waveform = audio(path)
        cuts = []
        if args.asr_semantic_halves or args.asr_target_seconds:
            metadata = json.loads(path.with_suffix(".json").read_text())
            counts = metadata.get("asr_frame_counts", metadata["semantic_counts"])
            if args.asr_target_seconds:
                cuts = semantic_splits(counts, waveform.size, args.asr_target_seconds)
            elif len(counts) > 1:
                cuts = [round(waveform.size * sum(counts[:len(counts) // 2]) / sum(counts))]
        segments = [transcribe(piece) for piece in np.split(waveform, cuts)]
        transcript = " ".join(text for text, _ in segments)
        embedding = vector(waveform)
        embeddings[label, backend, path.stem] = embedding
        result = {"case": label, "backend": backend, "seed": int(path.stem.removeprefix("seed-")),
                  "asr_text": transcript, "target": target,
                  "asr_cuts_s": [cut / 16000 for cut in cuts],
                  "asr_segments": [{"text": text, "flags": flags} for text, flags in segments],
                  "character_errors": edit_counts(clean(target), clean(transcript)),
                  "phoneme_errors": edit_counts(pronunciation(target), pronunciation(transcript)),
                  "reference_speaker_cosine": cosine_similarity(ref_vector, embedding).item()}
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if not results:
        raise ValueError("No WAV files found")
    pairs = [{"case": label, "seed": int(seed.removeprefix("seed-")),
              "cpu_npu_speaker_cosine": cosine_similarity(cpu, embeddings[label, "npu", seed]).item()}
             for (label, backend, seed), cpu in embeddings.items()
             if backend == "cpu" and (label, "npu", seed) in embeddings]
    report = {"results": results, "pairs": pairs}
    if args.anchor_case:
        report["anchor_case"] = args.anchor_case
        for result in results:
            label, backend, seed = result["case"], result["backend"], f"seed-{result['seed']}"
            key = (args.anchor_case, backend, seed)
            if key not in embeddings:
                raise ValueError(f"Missing anchor {key}")
            result["anchor_speaker_cosine"] = cosine_similarity(embeddings[label, backend, seed], embeddings[key]).item()
            if backend == "npu" and (label, "fp32", seed) in embeddings:
                result["fp32_speaker_cosine"] = cosine_similarity(
                    embeddings[label, backend, seed], embeddings[label, "fp32", seed]).item()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
