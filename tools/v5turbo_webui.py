"""Serve the verified RK3588S V5 Turbo pipeline and keep a local request ledger."""

import argparse
from collections import OrderedDict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
from pathlib import Path
import queue
import re
import secrets
import signal
import sqlite3
from statistics import mean, quantiles
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter, time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import wave


if __package__:
    from .v5turbo_languages import FrontendError, LANGUAGES
else:
    from v5turbo_languages import FrontendError, LANGUAGES

STATIC = Path(__file__).resolve().with_name("v5turbo_webui_static")
VOICES = {"ri05": "Ri05", "jsut": "JSUT"}
STREAM_ID = "stream"
STREAM_VOICES = {STREAM_ID: "AR streaming"}
STAGES = ("front_ms", "s1_ms", "s2_ms", "dit_ms", "vocoder_ms")
PERIODS = {"24h": 86400, "7d": 604800, "all": None}
ID_PATTERN = r"[0-9a-f]{32}"
MODEL = "V5 Turbo · D · 11 layers, 2 steps"
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
REFERENCE_DURATION = (3, 10)


class ApiError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def public_job(row):
    item = dict(row)
    item["text"] = item["text"][:100] + ("…" if len(item["text"]) > 100 else "")
    item["metrics"] = json.loads(item["metrics"]) if item["metrics"] else None
    item["audio_url"] = f"/api/jobs/{item['id']}/audio" if item["status"] == "done" else None
    return item


class Ledger:
    def __init__(self, root):
        self.root = root
        self.audio = root / "audio"
        self.audio.mkdir(parents=True, exist_ok=True)
        self.reference_audio = root / "references"
        self.reference_audio.mkdir(exist_ok=True)
        self.path = root / "stats.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY, text TEXT NOT NULL, voice TEXT NOT NULL, seed INTEGER NOT NULL,
                    status TEXT NOT NULL, created_at REAL NOT NULL, started_at REAL, finished_at REAL,
                    queue_ms REAL, wall_ms REAL, metrics TEXT, error TEXT
                );
                CREATE INDEX IF NOT EXISTS jobs_created ON jobs (created_at DESC);
                CREATE TABLE IF NOT EXISTS reference_uploads (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, transcript TEXT NOT NULL,
                    duration_s REAL NOT NULL, created_at REAL NOT NULL
                );
            """)
            if "language" not in {row["name"] for row in db.execute("PRAGMA table_info(jobs)")}:
                db.execute("ALTER TABLE jobs ADD COLUMN language TEXT NOT NULL DEFAULT 'ja'")
            db.execute("UPDATE jobs SET status='error', finished_at=?, error=? WHERE status IN ('queued', 'running')",
                       (time(), "The service restarted. Generate the audio again."))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, job):
        with self.connect() as db:
            db.execute("INSERT INTO jobs (id, text, voice, seed, language, status, created_at) VALUES (?, ?, ?, ?, ?, 'queued', ?)",
                       (job["id"], job["text"], job["voice"], job["seed"], job["language"], time()))

    def add_reference(self, name, transcript, duration_s, audio):
        identifier = uuid4().hex
        path = self.reference_audio / f"{identifier}.wav"
        audio.replace(path)
        try:
            with self.connect() as db:
                db.execute("INSERT INTO reference_uploads VALUES (?, ?, ?, ?, ?)",
                           (identifier, name, transcript, duration_s, time()))
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return {"id": identifier, "name": name, "duration_s": duration_s}

    def references(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT id, name, duration_s FROM reference_uploads ORDER BY created_at")]

    def reference(self, identifier):
        with self.connect() as db:
            return db.execute("SELECT * FROM reference_uploads WHERE id=?", (identifier,)).fetchone()

    def start(self, identifier, queue_ms):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='running', started_at=?, queue_ms=? WHERE id=?",
                       (time(), queue_ms, identifier))

    def finish(self, identifier, wall_ms, metrics=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?, finished_at=?, wall_ms=?, metrics=?, error=? WHERE id=?",
                       ("error" if error else "done", time(), wall_ms,
                        json.dumps(metrics, allow_nan=False) if metrics is not None else None, error, identifier))

    def find(self, identifier):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise ApiError(HTTPStatus.NOT_FOUND, "Request not found.")
        return row

    def counts(self):
        with self.connect() as db:
            values = dict(db.execute("SELECT status, COUNT(*) FROM jobs WHERE status IN ('queued', 'running') GROUP BY status"))
        return {key: values.get(key, 0) for key in ("queued", "running")}

    def rows(self, period):
        since = time() - PERIODS[period] if PERIODS[period] else 0
        with self.connect() as db:
            return db.execute("SELECT * FROM jobs WHERE created_at>=? ORDER BY created_at DESC", (since,)).fetchall()

    def statistics(self, period):
        rows = self.rows(period)
        done = [json.loads(row["metrics"]) for row in rows if row["status"] == "done"]
        failures = sum(row["status"] == "error" for row in rows)
        latencies = [row["total_ms"] for row in done]
        percentiles = quantiles(latencies, n=100, method="inclusive") if len(latencies) > 1 else latencies * 99
        return {
            "total": len(rows), "completed": len(done), "failed": failures,
            "success_rate": len(done) / (len(done) + failures) if done or failures else None,
            "p50_ms": percentiles[49] if percentiles else None, "p95_ms": percentiles[94] if percentiles else None,
            "average_rtf": mean(row["rtf"] for row in done) if done else None,
            "audio_seconds": sum(row["duration_s"] for row in done),
            "stages": {stage: mean(row[stage] for row in done) for stage in STAGES} if done else {},
            "recent": [public_job(row) for row in rows[:30]],
        }

    def export_csv(self, period):
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        fields = (*STAGES, "reference_ms", "total_ms", "duration_s", "rtf", "semantic_tokens", "dit_chunks", "vocoder_windows", "first_pcm_ms")
        writer.writerow(("id", "created_utc", "voice", "seed", "status", "text", "queue_ms", "wall_ms", *fields, "error", "voice_name", "language"))
        voices = VOICES | STREAM_VOICES | {ref["id"]: ref["name"] for ref in self.references()}
        for row in self.rows(period):
            text = row["text"]
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            name = voices.get(row["voice"], row["voice"])
            if name.lstrip().startswith(("=", "+", "-", "@")):
                name = "'" + name
            stamp = datetime.fromtimestamp(row["created_at"], tz=timezone.utc).isoformat(timespec="seconds")
            metrics = json.loads(row["metrics"]) if row["metrics"] else {}
            writer.writerow((row["id"], stamp, row["voice"], row["seed"], row["status"], text, row["queue_ms"],
                             row["wall_ms"], *(metrics.get(field) for field in fields), row["error"], name, row["language"]))
        return output.getvalue().encode("utf-8-sig")


def upload_fields(content_type, body):
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body)
    if message.get_content_type() != "multipart/form-data" or not message.is_multipart() or message.defects:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid reference upload form.")
    fields = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name not in ("audio", "transcript", "name") or name in fields or part.is_multipart():
            raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid reference upload fields.")
        fields[name] = (part.get_payload(decode=True), part.get_filename())
    if not fields.get("audio", (None,))[0] or not fields.get("transcript", (None,))[0]:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Choose reference audio and enter its exact Japanese transcript.")
    return fields


def reference_format(data):
    if data[:4] in (b"RIFF", b"RF64") and data[8:12] == b"WAVE":
        return "wav"
    if data.startswith(b"ID3") or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0):
        return "mp3"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"OggS"):
        return "ogg"
    if data[4:8] == b"ftyp":
        return "mov"
    raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Upload WAV, MP3, M4A, FLAC or OGG audio.")


def normalize_reference(data, root, demuxer):
    source, target = root / "source", root / "reference.wav"
    source.write_bytes(data)
    flags = ["-enable_drefs", "0"] if demuxer == "mov" else []
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
                        "-protocol_whitelist", "file,pipe", "-threads", "1", "-f", demuxer, *flags,
                        "-i", str(source), "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", str(REFERENCE_DURATION[1] + 0.25),
                        "-ar", "32000", "-ac", "1", "-c:a", "pcm_s16le", str(target)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True, timeout=15)
        with wave.open(str(target), "rb") as audio:
            seconds = audio.getnframes() / audio.getframerate()
    except FileNotFoundError as exc:
        raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "The audio decoder is unavailable.") from exc
    except (subprocess.SubprocessError, wave.Error, EOFError) as exc:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Cannot decode this file. Check the audio or export it again.") from exc
    if seconds < REFERENCE_DURATION[0]:
        raise ApiError(HTTPStatus.BAD_REQUEST, f"The clip is only {seconds:.2f} seconds long. Upload 3–10 seconds of speech.")
    if seconds > REFERENCE_DURATION[1]:
        raise ApiError(HTTPStatus.BAD_REQUEST, "Trim the reference to 10 seconds or less.")
    return target, seconds


def split_text(text, language="ja"):
    clauses = []
    for line in text.splitlines():
        # A full stop inside a decimal or acronym must stay in the same phrase.
        phrases = re.split(r"(?<=[。！？!?])(?=[^。！？!?])|(?<!\b[A-Za-z]\.)(?<!Mr\.)(?<!Dr\.)(?<=\.)\s+", line.strip())
        phrases = [part.strip() for part in phrases if any(ch.isalnum() for ch in part)]
        if phrases and phrases[-1][-1] not in "。！？!?、，,.…":
            phrases[-1] += "." if language in ("en", "ko", "all_ko") or phrases[-1][-1].isascii() else "。"
        clauses.extend(part.strip() for part in phrases if part.strip())
    return clauses


def board_pipeline(root):
    from v5turbo_s1_long import Pipeline

    assets = root / "s1-independent"
    variant = assets / "variants"
    references = assets / "reference"
    args = SimpleNamespace(
        backend="rk3588", weights=root / "weights", speech_weights=root / "weights",
        reference_wav=references / "ri05/Ri05_06_010.wav", reference_text=references / "ri05/Ri05.txt",
        extra_references={"jsut": (references / "jsut/reference.wav", references / "jsut/reference.txt")},
        checkpoint=assets / "checkpoints/d.pt", student_model=assets / "rknn/d.rknn",
        student_library=root / "s1-students/libstudent.so", fixed_semantics=None,
        models=variant, dit_model=variant / "dit-half-two.rknn", acoustic_library=variant / "libacoustics.so",
        wavenet_model=variant / "wavenet-2d.rknn", vocoder_buckets=(136, 408), dit_steps=2,
        clause_s2=False, split_punctuation=True, duration_prior=None, duration_prior_weight=0.0,
        vocoder_overlap=26, denorm_once=True, audit=False, dynamic_references=True,
    )
    return Pipeline(args)


class LiveAudio:
    """Replay the start for late listeners while inference is running."""

    def __init__(self):
        self.changed = threading.Condition()
        self.parts = []
        self.finished = False

    def publish(self, samples):
        raw = (samples.clip(-1, 1) * 32767).astype("<i2").tobytes()
        with self.changed:
            self.parts.append(raw)
            self.changed.notify_all()

    def finish(self):
        with self.changed:
            self.finished = True
            self.changed.notify_all()

    def read(self):
        index = 0
        while True:
            with self.changed:
                self.changed.wait_for(lambda: index < len(self.parts) or self.finished)
                if index == len(self.parts):
                    return
                part = self.parts[index]
                index += 1
            yield part


class Application:
    def __init__(self, args):
        self.args = args
        self.ledger = Ledger(args.state)
        self.jobs = queue.Queue(maxsize=args.queue)
        self.lock = threading.Lock()
        self.live = {}
        self.upload_lock = threading.Lock()
        self.stop = threading.Event()
        self.state = "loading"
        self.voices = STREAM_VOICES if args.mode == "stream" else VOICES
        self.languages = LANGUAGES if args.mode == "stream" else {"ja": "Japanese"}
        self.default_language = "en" if args.mode == "stream" else "ja"
        self.reference_language = getattr(args, "reference_language", "ja")
        self.worker = threading.Thread(target=self.work, name="rknn", daemon=True)

    def submit(self, payload):
        if not isinstance(payload, dict):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Provide text and a reference voice.")
        text = payload.get("text")
        if not isinstance(text, str) or not any(ch.isalnum() for ch in text):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Enter some text to read aloud.")
        text = text.strip()
        if len(text) > self.args.max_chars:
            raise ApiError(HTTPStatus.BAD_REQUEST, f"Split the text into requests of at most {self.args.max_chars} characters.")
        voice = payload.get("voice", next(iter(self.voices)))
        if not isinstance(voice, str) or (voice not in self.voices and (self.args.mode == "stream" or self.ledger.reference(voice) is None)):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Select an available voice.")
        language = payload.get("language", self.default_language)
        if not isinstance(language, str) or language not in self.languages:
            message = "The fast D model supports Japanese only. Use streaming for other languages." if self.args.mode == "fast" else "Unsupported text language."
            raise ApiError(HTTPStatus.BAD_REQUEST, message)
        seed = payload.get("seed")
        if seed is None:
            seed = secrets.randbits(32)
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Seed must be an integer from 0 to 4294967295.")
        job = {"id": uuid4().hex, "text": text, "language": language, "voice": voice, "seed": seed, "clock": perf_counter()}
        with self.lock:
            if self.state != "ready":
                raise ApiError(HTTPStatus.SERVICE_UNAVAILABLE, "The model is still loading. Try again shortly.")
            if self.jobs.full():
                raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "The queue is full. Try again shortly.")
            self.ledger.add(job)
            if voice == STREAM_ID:
                self.live[job["id"]] = LiveAudio()
            self.jobs.put_nowait(job)
        return public_job(self.ledger.find(job["id"]))

    def upload_reference(self, fields):
        data, filename = fields["audio"]
        demuxer = reference_format(data)
        transcript = fields["transcript"][0].decode("utf-8").strip()
        name = fields.get("name", (b"",))[0].decode("utf-8").strip()
        name = name or (Path(filename).stem if filename else "Custom reference")
        name = " ".join(name.split())[:48]
        if not any(ch.isalnum() for ch in transcript) or len(transcript) > 400:
            raise ApiError(HTTPStatus.BAD_REQUEST, "Enter the Japanese transcript in 400 characters or fewer.")
        if not self.upload_lock.acquire(blocking=False):
            raise ApiError(HTTPStatus.TOO_MANY_REQUESTS, "Another reference is being processed. Try again shortly.")
        try:
            with TemporaryDirectory(dir=self.ledger.reference_audio) as directory:
                audio, seconds = normalize_reference(data, Path(directory), demuxer)
                return self.ledger.add_reference(name, transcript, seconds, audio)
        finally:
            self.upload_lock.release()

    def work(self):
        pipe = None
        try:
            import torch
            from v5turbo_reference import phonemes, write_wav
            from v5turbo_s1_long import s1_phrase_texts

            torch.set_num_threads(self.args.threads)
            with torch.inference_mode():
                if self.args.mode == "stream":
                    from v5turbo_stream import open_stream
                    pipe = open_stream(self.args.board_root, self.reference_language)
                else:
                    pipe = board_pipeline(self.args.board_root)
                references = OrderedDict()
                self.state = "ready"
                logging.info("RKNN models and reference voices are ready")
                while not self.stop.is_set():
                    try:
                        job = self.jobs.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    identifier = job["id"]
                    self.ledger.start(identifier, (perf_counter() - job["clock"]) * 1000)
                    tmp = self.ledger.audio / f"{identifier}.tmp"
                    error = None
                    metrics = None
                    try:
                        clauses = split_text(job["text"], job["language"])
                        if job["voice"] != STREAM_ID:
                            try:
                                phrases = s1_phrase_texts(clauses, True)
                                if not phrases or any(phonemes(phrase).numel() > 128 for phrase in phrases):
                                    raise ValueError("S1 limiting span")
                            except ValueError as exc:
                                raise ApiError(HTTPStatus.BAD_REQUEST, "A phrase is too long or unreadable. Split it with Japanese punctuation.") from exc
                        reference_start = perf_counter()
                        voice = job["voice"]
                        if voice == STREAM_ID:
                            pass  # The streaming pipeline owns a fixed reference.
                        elif voice in VOICES:
                            pipe.select_reference(None if voice == "ri05" else voice)
                        else:
                            if voice not in references:
                                ref = self.ledger.reference(voice)
                                try:
                                    values = pipe.prepare_reference(self.ledger.reference_audio / f"{voice}.wav", ref["transcript"])
                                except (ValueError, OSError) as exc:
                                    raise ApiError(HTTPStatus.BAD_REQUEST, "Could not encode the reference. Check the audio and transcript, then try again.") from exc
                                references[voice] = values
                                if len(references) > 8:
                                    references.popitem(last=False)
                            references.move_to_end(voice)
                            pipe.activate_reference(references[voice], allow_padding=True)
                        reference_ms = (perf_counter() - reference_start) * 1000
                        if voice == STREAM_ID:
                            pcm, stats = pipe.synthesize(clauses, job["seed"], self.live[identifier].publish, job["language"])
                        else:
                            pcm, stats, _ = pipe.synthesize(clauses, job["seed"])
                        write_wav(tmp, pcm)
                        tmp.replace(self.ledger.audio / f"{identifier}.wav")
                        if voice == STREAM_ID:
                            metrics = stats
                        else:
                            metrics = {key: stats[key] for key in (*STAGES, "total_ms", "duration_s", "rtf", "vocoder_windows")}
                            metrics.update(semantic_tokens=sum(stats["semantic_counts"]), dit_chunks=len(stats["dit_target_frames"]),
                                           reference_ms=reference_ms if voice not in self.voices else 0.0)
                    except FrontendError as exc:
                        logging.exception("Frontend failed for %s", identifier)
                        error = str(exc)
                    except ApiError as exc:
                        error = str(exc)
                    except Exception:
                        logging.exception("Synthesis failed for %s", identifier)
                        error = "Synthesis failed. Try again or check the server log."
                    finally:
                        tmp.unlink(missing_ok=True)
                    self.ledger.finish(identifier, (perf_counter() - job["clock"]) * 1000, metrics, error)
                    with self.lock:
                        stream = self.live.pop(identifier, None)
                    if stream is not None:
                        stream.finish()
        except Exception:
            self.state = "unavailable"
            logging.exception("RKNN worker is unavailable")
        finally:
            if pipe is not None:
                pipe.close()


class RequestHandler(BaseHTTPRequestHandler):
    timeout = 12
    server_version = "V5TurboWebUI/1.0"
    static_files = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"),
                    "/app.js": ("app.js", "text/javascript")}

    def log_message(self, fmt, *args):
        return

    def send_data(self, status, data, content_type, **headers):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'")
        for key, value in headers.items():
            self.send_header(key.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def send_json(self, status, obj):
        self.send_data(status, json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

    def serve_audio(self, identifier, download):
        job = self.server.app.ledger.find(identifier)
        path = self.server.app.ledger.audio / f"{identifier}.wav"
        if job["status"] != "done" or not path.is_file():
            raise ApiError(HTTPStatus.NOT_FOUND, "Audio is not ready yet.")
        with path.open("rb") as audio:
            size = path.stat().st_size
            first, last = 0, size - 1
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", header)
                if match and any(match.groups()):
                    lo, hi = match.groups()
                    first = int(lo) if lo else max(0, size - int(hi))
                    last = min(last, int(hi)) if lo and hi else last
                if not match or not any(match.groups()) or first > last:
                    return self.send_data(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, b"", "audio/wav", Content_Range=f"bytes */{size}")
            count = last - first + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT if header else HTTPStatus.OK)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(count))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "private, max-age=3600")
            if header:
                self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
            if download:
                self.send_header("Content-Disposition", f'attachment; filename="v5turbo-{identifier[:8]}.wav"')
            self.end_headers()
            if self.command != "HEAD":
                audio.seek(first)
                while count:
                    part = audio.read(min(65536, count))
                    if not part:
                        break
                    self.wfile.write(part)
                    count -= len(part)

    def serve_stream(self, identifier):
        app = self.server.app
        with app.lock:
            stream = app.live.get(identifier)
        if stream is None:
            job = app.ledger.find(identifier)
            if job["status"] != "done" or job["voice"] != STREAM_ID:
                raise ApiError(HTTPStatus.NOT_FOUND, "No audio stream is available for this request.")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("X-Audio-Format", "s16le;rate=48000;channels=1")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return
        if stream is not None:
            for part in stream.read():
                self.wfile.write(part)
        else:
            with wave.open(str(app.ledger.audio / f"{identifier}.wav"), "rb") as wav:
                while part := wav.readframes(32768):
                    self.wfile.write(part)

    def dispatch(self):
        app = self.server.app
        url = urlsplit(self.path)
        if self.command == "POST":
            if url.path == "/api/references" and app.args.mode == "fast":
                if self.headers.get_content_type() != "multipart/form-data":
                    raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Use the reference upload form.")
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                    if not 0 < size <= MAX_UPLOAD_BYTES:
                        raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Reference uploads are limited to 8 MiB.")
                    fields = upload_fields(self.headers["Content-Type"], self.rfile.read(size))
                    saved = app.upload_reference(fields)
                except UnicodeError as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, "Use UTF-8 for the transcript.") from exc
                except ValueError as exc:
                    raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid reference upload request.") from exc
                return self.send_json(HTTPStatus.CREATED, saved)
            if url.path != "/api/jobs":
                raise ApiError(HTTPStatus.NOT_FOUND, "Endpoint not found.")
            if self.headers.get_content_type() != "application/json":
                raise ApiError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send a JSON request.")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is empty or too large.")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
            except (ValueError, UnicodeError) as exc:
                raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid request format.") from exc
            return self.send_json(HTTPStatus.ACCEPTED, app.submit(payload))
        query = parse_qs(url.query)
        if url.path in self.static_files:
            name, content_type = self.static_files[url.path]
            return self.send_data(HTTPStatus.OK, (STATIC / name).read_bytes(), f"{content_type}; charset=utf-8")
        if url.path in ("/api/status", "/healthz"):
            status = HTTPStatus.SERVICE_UNAVAILABLE if url.path == "/healthz" and app.state != "ready" else HTTPStatus.OK
            voices = dict(app.voices)
            if app.args.mode == "fast":
                voices.update({ref["id"]: ref["name"] for ref in app.ledger.references()})
            return self.send_json(status, {"state": app.state, "model": MODEL if app.args.mode == "fast" else "AR · 22-layer DiT", "voices": voices,
                                          "languages": app.languages, "default_language": app.default_language,
                                          "reference_language": app.reference_language,
                                          "max_chars": app.args.max_chars, **app.ledger.counts()})
        if url.path in ("/api/stats", "/api/stats.csv"):
            period = query.get("period", ["24h"])[0]
            if period not in PERIODS:
                raise ApiError(HTTPStatus.BAD_REQUEST, "Invalid time range.")
            if url.path.endswith(".csv"):
                return self.send_data(HTTPStatus.OK, app.ledger.export_csv(period), "text/csv; charset=utf-8",
                                      Content_Disposition='attachment; filename="v5turbo-stats.csv"')
            return self.send_json(HTTPStatus.OK, app.ledger.statistics(period))
        match = re.fullmatch(fr"/api/jobs/({ID_PATTERN})(/audio|/stream)?", url.path)
        if match:
            identifier, audio = match.groups()
            if audio == "/stream":
                return self.serve_stream(identifier)
            if audio:
                return self.serve_audio(identifier, "download" in query)
            return self.send_json(HTTPStatus.OK, public_job(app.ledger.find(identifier)))
        raise ApiError(HTTPStatus.NOT_FOUND, "Page not found.")

    def do_GET(self):
        try:
            self.dispatch()
        except ApiError as exc:
            self.send_json(exc.status, {"error": str(exc)})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    do_POST = do_GET
    do_HEAD = do_GET


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7865)
    parser.add_argument("--mode", choices=("stream", "fast"), default="stream")
    parser.add_argument("--reference-language", choices=LANGUAGES, default="ja",
                        help="Language of runtime/reference.txt in stream mode")
    parser.add_argument("--board-root", type=Path, default=Path("runtime"))
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--queue", type=int, default=4)
    parser.add_argument("--max-chars", type=int, default=600)
    args = parser.parse_args()
    if args.mode == "fast" and args.reference_language != "ja":
        parser.error("The D student uses Japanese references only")
    if min(args.threads, args.queue, args.max_chars) < 1:
        parser.error("Threads, queue and text limit must be positive")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = Application(args)

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    with ThreadingHTTPServer((args.bind, args.port), RequestHandler) as server:
        server.app = app
        app.worker.start()
        logging.info("Web UI serving on http://%s:%s", args.bind, args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            app.stop.set()
            app.worker.join(timeout=25)


if __name__ == "__main__":
    main()
