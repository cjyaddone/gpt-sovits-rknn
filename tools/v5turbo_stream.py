"""Run S1, DiT and vocoding in order on separate workers."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import ctypes
import logging
import re
from queue import SimpleQueue
from threading import Event, Thread
from time import perf_counter

import numpy as np
import torch

from v5turbo_ar_arm import ArmDecoder
from v5turbo_integrated import check, pointer
from v5turbo_reference import load_s1, SAMPLE_RATE, V5_TEMPERATURE
from v5turbo_languages import Frontend, FrontendError
from v5turbo_s1_long import HOP, Pipeline

FRAMES = 256
FIRST_CODES = 44
CHUNK_CODES = 50
LOOKAHEAD = 4
LEFT_CODES = 12
VOCODER_HALO = 12
ROLLING = 32


def phrase_groups(clauses, frontend, language):
    # Keep phones and per-phone features aligned across merged and split clauses.
    def pieces(text):
        if len(text) <= 240:
            phones, features = frontend.encode(text, language)
            if phones.numel() <= 104:
                yield phones, features
                return
        cuts = [m.start() for m in re.finditer(r"[、，,；;]", text)] or [m.start() for m in re.finditer(r"\s+", text)]
        cuts = [i for i in cuts if i and text[i+1:].strip()]
        if not cuts:
            if len(text) <= 240 and phones.numel() <= 128:
                yield phones, features
                return
            raise FrontendError("Phrase too long. Split it with a comma, a space or a period.")
        cut = min(cuts, key=lambda i: abs(i - len(text) / 2))
        yield from pieces(text[:cut].strip())
        yield from pieces(text[cut+1:].strip())

    pending = []
    size = 0
    for clause in clauses:
        for phones, features in pieces(clause):
            if pending and size + phones.numel() > 104:
                yield tuple(torch.cat(items, dim=-1) for items in zip(*pending))
                pending.clear()
                size = 0
            pending.append((phones, features))
            size += phones.numel()
            if size >= 24:
                yield tuple(torch.cat(items, dim=-1) for items in zip(*pending))
                pending.clear()
                size = 0
    if pending:
        yield tuple(torch.cat(items, dim=-1) for items in zip(*pending))


def open_stream(root, reference_language="ja"):
    """Load a single base-model voice, using only the 256 / 136 frame graphs."""
    models = root / "stream"
    ref_text = root / "reference.txt"
    frontend = Frontend(root / "weights")
    reference = frontend.encode(ref_text.read_text(encoding="utf-8"), reference_language)
    args = SimpleNamespace(
        reference_phones=reference[0],
        backend="rk3588", stream_only=True, weights=root / "weights", speech_weights=None,
        reference_wav=root / "reference.wav", reference_text=ref_text, fixed_semantics=None,
        models=models, dit_model=models / "dit-256.rknn", acoustic_library=models / "libacoustics.so",
        wavenet_model=models / "wavenet-2d.rknn", vocoder_buckets=(136,), dit_frames=FRAMES,
        dit_steps=2, clause_s2=False, split_punctuation=True, duration_prior=None,
        duration_prior_weight=0.0, vocoder_overlap=26, denorm_once=True, audit=False,
    )
    pipe = Pipeline(args)
    try:
        return Stream(pipe, args.weights / "s1v3.ckpt", frontend, reference)
    except BaseException:
        pipe.close()
        raise


class Stream:
    def __init__(self, pipe, checkpoint, frontend, reference):
        self.pipe = pipe
        self.frontend = frontend
        self.ref_phones, self.ref_bert = reference
        self.s1, max_tokens = load_s1(checkpoint)
        self.s1.t2s_transformer = ArmDecoder(self.s1)
        self.limit = min(max_tokens, 384)
        self.lib = pipe.acoustic.lib
        self.dit = pipe.acoustic.dit
        self.times = {n: pipe.dit.time_embed(torch.arange(n) / n).contiguous() for n in (2, 3, 4)}
        self.lengths = torch.tensor([FRAMES])
        self.masks = []
        select = getattr(self.lib, "rknn_set_core_mask", None)
        if select:
            select.argtypes = (ctypes.c_uint64, ctypes.c_int)
        for context in (self.dit, pipe.acoustic.vocoders[136]):
            mask = 7 if select and select(context, 7) == 0 else None
            self.masks.append(mask)
        if None in self.masks:
            logging.warning("RKNN did not accept all core assignments: %s", self.masks)

    def close(self):
        self.pipe.close()

    @torch.inference_mode()
    def produce(self, clauses, seed, messages, cancel, resume, language):
        start = perf_counter()
        waiting = frontend = 0.0
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                buffered = 0
                chunk = FIRST_CODES
                groups = phrase_groups(clauses, self.frontend, language)
                while True:
                    before = perf_counter()
                    group = next(groups, None)
                    frontend += perf_counter() - before
                    if group is None:
                        break
                    group, features = group
                    phones = torch.cat((self.ref_phones, group), dim=1)
                    bert = torch.cat((self.ref_bert, features), dim=-1)
                    count = 0
                    for part, final in self.s1.infer_panel_naive(
                        phones, torch.tensor([phones.shape[1]]), self.pipe.ref_codes,
                        bert, top_k=15, top_p=1,
                        temperature=1, early_stop_num=self.limit, streaming_mode=True, chunk_length=4,
                    ):
                        if cancel.is_set():
                            return
                        if part is not None:
                            count += part.shape[1]
                            if count >= self.limit:
                                raise ValueError("Streaming S1 exceeded the phrase token limit")
                            messages.put((group, part))
                            buffered += part.shape[1]
                            if buffered >= chunk + LOOKAHEAD:
                                # S2 uses the same four CPU cores. Resume AR during NPU work.
                                paused = perf_counter()
                                resume.wait()
                                waiting += perf_counter() - paused
                                resume.clear()
                                if cancel.is_set():
                                    return
                                buffered -= chunk
                                chunk = CHUNK_CODES
                        if final and not count:
                            raise ValueError("S1 generated an empty phrase")
        except Exception as exc:
            messages.put(exc)
        finally:
            messages.put((None, (frontend, perf_counter() - start - waiting - frontend)))

    def mel_chunk(self, features, previous, rng, steps):
        width = features.shape[-1]
        prefix = FRAMES - width
        pipe = self.pipe
        end = min(pipe.ref_mel.shape[-1], pipe.ref_feature.shape[-1])
        if prefix > end:
            raise ValueError("Reference shorter than streaming window")
        prompt = torch.zeros(1, 100, FRAMES)
        prompt[..., :prefix] = pipe.ref_mel[..., end-prefix:end]
        text = torch.cat((pipe.ref_feature[..., end-prefix:end], features), dim=-1)
        if previous is not None:
            last_mel, last_features = previous
            keep = min(ROLLING, last_mel.shape[-1])
            prompt[..., prefix-keep:prefix] = last_mel[..., -keep:]
            text[..., prefix-keep:prefix] = last_features[..., -keep:]
        condition = pipe.dit.prepare_static_cache(prompt, self.lengths, text)["condition"].contiguous()
        x = np.zeros((1, 100, FRAMES), dtype=np.float32)
        x[..., prefix:] = rng.standard_normal((1, 100, width), dtype=np.float32) * V5_TEMPERATURE
        mel = np.empty((1, 100, width), dtype=np.float32)
        check(self.lib.v5_dit_sample_steps(
            self.dit, pointer(x), pointer(condition.numpy()), pointer(self.times[steps].numpy()),
            prefix, steps, pointer(mel), None), "Streaming DiT")
        return torch.from_numpy(mel)

    def synthesize(self, clauses, seed, publish, language="ja"):
        start = perf_counter()
        rng = np.random.default_rng(seed)
        messages, cancel, resume = SimpleQueue(), Event(), Event()
        producer = Thread(target=self.produce, args=(clauses, seed, messages, cancel, resume, language), daemon=True)
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-vocoder")
        producer.start()
        groups, codes, sources, chunks, timings = [], [], [], [], []
        s2 = dit = vocoder = 0.0
        windows = cursor = 0
        previous = finished = first = None
        pending = None

        @torch.inference_mode()
        def render(joined, offset, limit, timing):
            nonlocal first, windows, vocoder
            started = perf_counter()

            def emit(window, lo, hi):
                nonlocal first
                part = window[max(0, offset-lo*HOP):min(hi*HOP, limit)-lo*HOP]
                if not len(part) or not np.isfinite(part).all():
                    raise ValueError("Invalid streaming PCM")
                if first is None:
                    first = perf_counter()
                publish(part)
                chunks.append(part)

            _, plan, _ = self.pipe.vocode(joined, on_window=emit)
            now = perf_counter()
            vocoder += now - started
            windows += len(plan)
            timing["ready_ms"] = (now-start)*1000
            timings.append(timing)

        try:
            while True:
                chunk = CHUNK_CODES if cursor else FIRST_CODES
                while finished is None and len(sources) - cursor < chunk + LOOKAHEAD:
                    entry = messages.get()
                    if isinstance(entry, Exception):
                        raise entry
                    group, value = entry
                    if group is None:
                        finished = value
                        break
                    if not groups or groups[-1] is not group:
                        groups.append(group)
                    codes.append(value)
                    sources.extend([len(groups)-1] * value.shape[-1])
                remaining = len(sources) - cursor
                if remaining <= 0:
                    break
                last = finished is not None and remaining <= chunk + LOOKAHEAD
                take = remaining if last else chunk
                end = cursor + take
                low = max(cursor - LEFT_CODES, 0)
                high = min(len(sources), end + LOOKAHEAD)
                phones = torch.cat(groups[sources[low]:sources[high-1]+1], dim=1)
                batch = torch.cat(codes, dim=1)[:, low:high].contiguous()
                before = perf_counter()
                features, _ = self.pipe.model.decode_encp(batch[None], phones, self.pipe.spec, self.pipe.speaker)
                features = features[..., 4*(cursor-low):4*(end-low)].contiguous()
                after_features = perf_counter()
                resume.set()
                s2 += after_features - before
                # The previous vocoder can still be emitting its first window.
                # Until it starts playback the entire prior chunk is in reserve.
                playback = first or after_features
                lead = 0 if not cursor else playback + (4*cursor - VOCODER_HALO) / 100 - after_features
                if not cursor:
                    steps = 3 if after_features - start <= 1.15 else 2
                elif lead >= 2.2 and after_features - start <= 0.8 * (4*cursor / 100):
                    steps = 4
                else:
                    steps = 3 if lead >= 1.45 else 2
                mel = self.mel_chunk(features, previous, rng, steps)
                after_mel = perf_counter()
                dit += after_mel - after_features
                # Recompute the delayed tail with both sides available to the vocoder.
                joined = mel if previous is None else torch.cat((previous[0][..., -2*VOCODER_HALO:], mel), dim=-1)
                offset = 0 if previous is None else VOCODER_HALO * HOP
                limit = joined.shape[-1] * HOP - (0 if last else VOCODER_HALO * HOP)

                # Keep one outstanding vocoder call. Surface any exception
                # before publishing the next chunk or completing the job.
                if pending is not None:
                    pending.result()
                timing = dict(frames=take*4, steps=steps, samples=limit-offset, lead_s=lead,
                              features_ms=(after_features-start)*1000, mel_ms=(after_mel-start)*1000)
                pending = pool.submit(render, joined, offset, limit, timing)
                previous = mel, features
                cursor = end
                if last:
                    break
            if pending is not None:
                pending.result()
        finally:
            cancel.set()
            resume.set()
            producer.join()
            pool.shutdown(wait=True)
        if not chunks or finished is None:
            raise ValueError("Incomplete stream")
        audio = np.concatenate(chunks)
        if len(audio) != cursor * 4 * HOP:
            raise RuntimeError("Unexpected streaming sample count")
        total = perf_counter() - start
        duration = len(audio) / SAMPLE_RATE
        frontend, semantic = finished
        stats = dict(front_ms=frontend*1000, s1_ms=semantic*1000, s2_ms=s2*1000,
                     dit_ms=dit*1000, vocoder_ms=vocoder*1000, total_ms=total*1000, duration_s=duration,
                     rtf=total/duration, vocoder_windows=windows, first_pcm_ms=(first-start)*1000,
                     semantic_tokens=cursor, dit_chunks=len(timings), stream_chunks=timings,
                     model="ar-stream", npu_masks=self.masks, reference_ms=0.0)
        return audio, stats
