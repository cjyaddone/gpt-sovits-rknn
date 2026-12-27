"""Exercise the upstream G2P and BERT locally. Run with the export/inference PYTHONPATH."""
import argparse
from pathlib import Path
import torch
from v5turbo_languages import Frontend, LANGUAGES
from v5turbo_stream import phrase_groups

EXAMPLES = {
    "en": "Good morning. The train leaves at seven.",
    "ja": "今日はいい天気ですね。", "zh": "今天天气很好。",
    "yue": "今日天氣好好。", "ko": "오늘 날씨가 좋네요.",
    "auto": "你好。Good morning! 今日はいい天気ですね。",
    "auto_yue": "大家好。Good morning!",
}


@torch.inference_mode()
def check(frontend, language, text):
    groups = list(phrase_groups([text], frontend, language))
    assert groups
    for phones, bert in groups:
        assert 0 < phones.numel() <= 128
        assert bert.shape == (1, 1024, phones.numel()) and torch.isfinite(bert).all()
    contextual = any(bool(bert.any()) for _, bert in groups)
    if language not in ("auto", "auto_yue"):
        assert contextual == (language in ("zh", "all_zh"))
    print(language, sum(p.numel() for p, _ in groups), "phones, Mandarin BERT", contextual, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runtime/weights"))
    parser.add_argument("--languages", choices=LANGUAGES, nargs="+", default=list(LANGUAGES))
    args = parser.parse_args()
    torch.set_num_threads(4)
    frontend = Frontend(args.weights)
    for mode in args.languages:
        check(frontend, mode, EXAMPLES[mode.removeprefix("all_")])
    if "zh" in args.languages and "en" in args.languages:
        check(frontend, "zh", "你好，Welcome to the museum. 请进。")
