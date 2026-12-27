"""Host-only checks. No board, ML stack, weights or network required."""
import json
import re
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from report import paired, read, streaming, ten_seconds, playback
from tools.v5turbo_languages import LANGUAGES, route, FrontendError
from plot import chart
from tools.v5turbo_webui import Application, ApiError, Ledger, split_text


class Measurements(unittest.TestCase):
    def test_against_archived_summary(self):
        for name, s in paired().items():
            expected = read("acoustic-summary")["board_dit"][name]
            self.assertAlmostEqual(s["total_s"], expected["runtime"]["total_ms"] / 1000)
            self.assertAlmostEqual(s["rtf"], expected["runtime"]["rtf"])
            self.assertAlmostEqual(s["per"], expected["quality"]["per"])
            self.assertEqual(s["deletions"], expected["quality"]["deletions"])

    def test_stream(self):
        for _, batch in streaming():
            self.assertEqual(batch["n"], 3)
        for row in read("stream"):
            self.assertTrue(row["wav_match"])
            self.assertEqual(row["npu_masks"], [7, 7])
            self.assertAlmostEqual(row["duration_s"], row["semantic_tokens"] * .04)
            self.assertAlmostEqual(row["total_ms"] / (1000 * row["duration_s"]), row["rtf"])
            self.assertLessEqual(row["first_pcm_ms"], row["first_http_ms"])
            self.assertTrue(set(row["steps"]) <= {2, 3, 4})

    def test_rebuild(self):
        original = read("stream")
        rebuilt = read("stream-rebuild")
        self.assertEqual(len(rebuilt), len(original))
        for a, b in zip(original, rebuilt):
            for key in ("case", "seed", "npu_masks"):
                self.assertEqual(a[key], b[key])
            self.assertTrue(b["wav_match"])
            self.assertAlmostEqual(b["total_ms"] / (1000 * b["duration_s"]), b["rtf"])
        for key in ("mel_frames", "output_samples", "relative_rmse"):
            self.assertAlmostEqual(read("vocoder-replay")[key], read("vocoder-rebuild")[key])

    def test_ten_second_pairs(self):
        scores = ten_seconds()
        self.assertEqual(len(scores), 5)
        for variant in scores:
            rows = read(f"ten/{variant}")
            self.assertEqual({(r["case"], r["repeat"]) for r in rows},
                             {(case, i) for case in ("museum", "atelier") for i in (1, 2, 3)})
            for row in rows:
                self.assertAlmostEqual(row["rtf"], row["total_ms"] / 10000)
                self.assertEqual(sum(row["dit_target_frames"]), 1000)

    def test_browser_output_clock(self):
        self.assertEqual(playback()["count"], 6)
        for row in read("playback"):
            self.assertAlmostEqual(row["buffer_ms"], 50, delta=10)
            self.assertLess(row["first_pcm_ms"], row["scheduled_ms"])
            self.assertLess(row["scheduled_ms"], row["playback_ms"])

    def test_multilingual_outputs(self):
        results = read("languages")
        self.assertEqual(results["sample_rate"], 48000)
        self.assertEqual({r["language"] for r in results["checks"]}, {"en", "ja", "zh", "ko", "yue", "auto"})
        self.assertTrue(all(r["samples"] > 0 for r in results["checks"]))

    def test_assets(self):
        self.assertEqual((ROOT / "assets/latency.svg").read_text(), chart())
        for svg in (ROOT / "assets").glob("*.svg"):
            ET.parse(svg)
        for file in (ROOT / "benchmarks").glob("*.json"):
            json.loads(file.read_text())

    def test_local_links(self):
        for doc in [*ROOT.glob("*.md"), *(ROOT / "docs").rglob("*.md"), *(ROOT / "benchmarks").glob("*.md")]:
            for link in re.findall(r'\]\(([^)\s]+)\)', doc.read_text()):
                if not link.startswith(("https://", "http://", "#")):
                    self.assertTrue((doc.parent / link.split("#")[0]).exists(), f"{doc.name}: {link}")


class WebUI(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.args = SimpleNamespace(state=Path(work.name), queue=1, max_chars=128, mode="stream")
        self.app = Application(self.args)
        self.app.state = "ready"

    def test_job_and_recovery(self):
        job = self.app.submit({"text": "Good morning!", "seed": 0})
        self.assertEqual(job["language"], "en")
        self.assertEqual(job["voice"], "stream")
        self.assertIn(job["id"], self.app.live)
        with self.assertRaises(ApiError) as raised:
            self.app.submit({"text": "朝です。"})
        self.assertEqual(raised.exception.status, 429)
        self.assertEqual(Ledger(self.args.state).find(job["id"])["status"], "error")

    def test_validation(self):
        for bad in ({"voice": "missing"}, {"seed": True}, {"seed": -1}, {"text": "。"}):
            with self.assertRaises(ApiError):
                self.app.submit({"text": "明日", **bad})

    def test_default_ui(self):
        html = (ROOT / "tools/v5turbo_webui_static/index.html").read_text()
        self.assertIn('<html lang="en">', html)
        self.assertIn('<option value="en">English</option>', html)
        self.assertNotRegex(html, r"[一-鿿]")
        self.assertEqual(self.app.languages[self.app.default_language], "English")
        self.assertEqual(self.app.reference_language, "ja")

    def test_language_selection(self):
        job = self.app.submit({"text": "今天好。Hello!", "language": "auto"})
        self.assertEqual(job["language"], "auto")
        self.assertEqual(self.app.jobs.get_nowait()["language"], "auto")
        self.assertIn(",auto", self.app.ledger.export_csv("all").decode())
        for invalid in ("xx", None, ["en"], "", "EN"):
            with self.assertRaises(ApiError):
                self.app.submit({"text": "Hi", "language": invalid})
        self.assertEqual(split_text("Dr. Kim paid 3.50. Next line!", "en"), ["Dr. Kim paid 3.50.", "Next line!"])
        self.assertEqual(split_text("안녕하세요", "ko"), ["안녕하세요."])

    def test_language_routes(self):
        def segments(text, default):
            return [{"lang": "zh", "text": "你好。"}, {"lang": "en", "text": "Hi!"}]

        self.assertEqual(len(LANGUAGES), 11)
        self.assertEqual(route("你好。Hi!", "auto_yue", segments), [("yue", "你好。"), ("en", "Hi!")])
        self.assertEqual(route("你好。Hi!", "auto", segments)[0][0], "zh")
        self.assertEqual(route("你好。Hi!", "ja", segments)[0][0], "ja")
        self.assertEqual(route("今日", "all_ja"), [("ja", "今日")])
        with self.assertRaises(FrontendError):
            route("test", "xx")

    def test_fast(self):
        self.args.mode = "fast"
        app = Application(self.args)
        app.state = "ready"
        with self.assertRaises(ApiError):
            app.submit({"text": "Good morning!", "language": "en"})
        job = app.submit({"text": "こんにちは。"})
        self.assertEqual(job["language"], "ja")
        self.assertEqual(job["voice"], "ri05")
        self.assertNotIn(job["id"], app.live)
        self.assertEqual(split_text("朝です。窓を開けて！\nはい"), ["朝です。", "窓を開けて！", "はい。"])


if __name__ == "__main__":
    unittest.main()
