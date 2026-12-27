"""Language routing for the base V5 Turbo model. Keep optional G2P imports lazy."""
import os
import re
from pathlib import Path

LANGUAGES = {
    "ja": "Japanese + English", "zh": "Mandarin + English", "en": "English",
    "yue": "Cantonese + English", "ko": "Korean + English",
    "auto": "Auto detect", "auto_yue": "Auto (Chinese as Cantonese)",
    "all_zh": "Mandarin (forced)", "all_yue": "Cantonese (forced)", "all_ja": "Japanese (forced)", "all_ko": "Korean (forced)",
}


class FrontendError(ValueError):
    """A message that can be shown to an offline service user."""


def route(text, language, segment=None):
    """Match upstream V2 language modes, bypassing detection on unambiguous explicit inputs."""
    if language not in LANGUAGES:
        raise FrontendError("Unsupported text language.")
    base = language.removeprefix("all_")
    auto = language in ("auto", "auto_yue")
    if base == "en" or (not auto and not re.search("[a-zA-Z]", text)):
        return [(base, text)]
    if segment is None:
        import text as upstream_text
        detector = Path(upstream_text.__file__).resolve().parents[1] / "pretrained_models/fast_langdetect/lid.176.bin"
        if not detector.is_file():
            raise FrontendError("Auto detection and mixed text require a local fast_langdetect/lid.176.bin file.")
        from text.LangSegmenter import LangSegmenter
        segment = LangSegmenter.getTexts
    default = ("zh" if base == "yue" else base) if language.startswith("all_") else ""
    parts = []
    for part in segment(text, default):
        lang = part["lang"]
        if not auto and lang != "en":
            lang = base
        if language == "auto_yue" and lang == "zh":
            lang = "yue"
        if lang not in ("ja", "zh", "en", "ko", "yue"):
            raise FrontendError("Could not detect the language. Select one manually.")
        if parts and parts[-1][0] == lang:
            parts[-1] = (lang, parts[-1][1] + part["text"])
        else:
            parts.append((lang, part["text"]))
    return parts


def check_resources(language, bert_dir):
    # Some upstream imports try downloading dictionaries or installing MeCab.
    if language == "zh":
        if not bert_dir.is_dir() or not Path("GPT_SoVITS/text/G2PWModel").is_dir():
            raise FrontendError("Mandarin requires local copies of chinese-roberta-wwm-ext-large and G2PWModel.")
        os.environ["bert_path"] = str(bert_dir.resolve())
    if language in ("en", "ko"):
        import nltk
        nltk.data.find("corpora/cmudict.zip")
        if language == "en":
            nltk.data.find("taggers/averaged_perceptron_tagger.zip")
        else:
            import importlib.util
            if importlib.util.find_spec("mecab") is None:
                raise FrontendError("Korean requires python-mecab-ko and its dictionary.")


class Frontend:
    def __init__(self, weights):
        self.bert_dir = Path(weights) / "chinese-roberta-wwm-ext-large"
        self.bert = None
        self.ready = set()

    def chinese_features(self, normalized, counts):
        import torch
        if self.bert is None:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.bert_dir, local_files_only=True)
            self.bert = AutoModel.from_pretrained(self.bert_dir, local_files_only=True, add_pooling_layer=False).eval()
        inputs = self.tokenizer(normalized, return_tensors="pt")
        if inputs.input_ids.shape[1] > self.bert.config.max_position_embeddings:
            raise FrontendError("This Mandarin phrase is too long. Add punctuation to split it.")
        with torch.inference_mode():
            hidden = self.bert(**inputs, output_hidden_states=True).hidden_states[-3][0, 1:-1]
            if hidden.shape != (len(counts), 1024):
                raise FrontendError("Chinese characters and BERT features do not align. Check the tokenizer or split the text.")
            return hidden.repeat_interleave(torch.tensor(counts), dim=0).T.float()

    def encode(self, text, language):
        import torch
        from text import cleaned_text_to_sequence
        from text.cleaner import clean_text

        text = re.sub(r" {2,}", " ", text.strip())
        if not text:
            raise FrontendError("Text and reference transcripts cannot be empty.")
        if text[-1] not in "。！？!?.,，…、":
            text += "." if language in ("en", "ko", "all_ko") else "。"
        phones, features = [], []
        try:
            for lang, span in route(text, language):
                if lang not in self.ready:
                    check_resources(lang, self.bert_dir)
                    self.ready.add(lang)
                symbols, counts, normalized = clean_text(span, lang, "v5turbo")
                ids = cleaned_text_to_sequence(symbols, "v5turbo")
                if not ids:
                    continue
                feature = self.chinese_features(normalized, counts) if lang == "zh" else torch.zeros(1024, len(ids))
                if feature.shape[1] != len(ids):
                    raise FrontendError("The text features and phoneme sequence have different lengths.")
                phones.extend(ids)
                features.append(feature)
        except (ImportError, LookupError, OSError) as exc:
            raise FrontendError(f"Missing local dependencies or dictionaries for {language}. Check the language guide and server log.") from exc
        if not phones:
            raise FrontendError("No readable text found for the selected language.")
        return torch.tensor([phones]), torch.cat(features, dim=1).unsqueeze(0)
