# Multilingual inference

[Home](../README.md) · [Deployment](deployment.md) · [简体中文](languages.zh-CN.md) · [Upstream frontend](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py)

Use the streaming profile for multilingual inference. It shares one S1, DiT, WaveNet, and vocoder across all supported languages. Set `--reference-language` to the language spoken in the reference recording and choose the target language in the WebUI or API. The streaming WebUI and API default to English (`en`), and the browser remembers your selection. The reference language defaults to Japanese (`ja`) to match the benchmark recording. Explicit language selection helps disambiguate characters shared by Japanese and Chinese. The fast D student supports Japanese.

| Target | Codes | Frontend |
|---|---|---|
| English | `en` | Text normalization, pronunciation dictionaries, and G2P |
| Mandarin | `zh` / `all_zh` | G2PW for polyphonic characters and 1,024-dimensional BERT features |
| Cantonese | `yue` / `all_yue` | ToJyutping with Cantonese phonemes |
| Japanese | `ja` / `all_ja` | Open JTalk |
| Korean | `ko` / `all_ko` | G2pK, MeCab, and Korean phonemes |
| Automatic segmentation | `auto` / `auto_yue` | Segment-level detection. `auto_yue` treats segments identified as Chinese as Cantonese. |

The 11 mode names follow upstream. The language modes support mixed English text. The `all_*` modes set a default language for segmentation and can still preserve separate English spans. Explicit single-language text can skip detection. Punctuation and short sentences may behave differently because this port handles phrase splitting, text limits, and streaming scheduling locally. Mandarin uses the third-to-last BERT layer, expanded to individual phonemes with `word2ph`. Other languages use zero-valued features. Splitting and merging phrases keeps the phonemes and features aligned. [Frontend implementation](../tools/v5turbo_languages.py)

## Install offline resources

Follow the deployment guide for the upstream checkout and base inference dependencies. Before taking the board offline, install the packages that match its architecture and make dictionaries and models available locally. Requests for a language with missing dependencies return an error. [Deployment setup](deployment.md#prepare-the-export-host-and-board)

| Feature | Packages and local resources |
|---|---|
| English | `g2p_en`, `nltk`, `inflect`, `wordsegment`, and the NLTK data below |
| Japanese | `pyopenjtalk-plus` and its local dictionary |
| Cantonese | `cn2an`, `pypinyin`, `ToJyutping` |
| Korean | `jamo`, `ko_pron`, `g2pk2`, `python-mecab-ko`, `python-mecab-ko-dic`, and the NLTK CMU dictionary. Match the CPU architecture and Python ABI. |
| Mandarin | `cn2an`, `pypinyin`, `jieba_fast`, `opencc-python-reimplemented`, and `onnxruntime`. Extract G2PW under `GPT_SoVITS/text/G2PWModel/`, with the ONNX file and its config directly inside. Place the BERT config, tokenizer, and weights under `runtime/weights/chinese-roberta-wwm-ext-large/`. [G2PW archive](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip) · [Chinese BERT weights](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) |
| Automatic detection or mixed text | `jieba`, `split-lang`, `fast_langdetect`, and the frontend for each language in the text. Place the FastText model under `GPT_SoVITS/pretrained_models/fast_langdetect/`. [lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) |

```bash
# Keep both the downloaded archives and the extracted NLTK data directories.
python -m nltk.downloader -d "$HOME/nltk_data" cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng

# From the repository root, with PYTHONPATH set as in the deployment guide.
python scripts/check-languages.py --weights runtime/weights --languages ja en yue
# Omit --languages to check all 11 modes and a mixed Mandarin/English input.
```

Mandarin loads two additional large models, raising first-request latency and memory use. Measure those costs on your target hardware. The published timing benchmarks used Japanese.

## WebUI and HTTP API

The following example uses a Japanese reference and synthesizes English. In the WebUI, select the target language under **Language** and use **Try an example** to load a matching sample. For an English reference transcript, use `--reference-language en`.

```bash
python tools/v5turbo_webui.py --mode stream --reference-language ja \
  --board-root runtime --state "$HOME/.local/share/gpt-sovits-rknn"

# From another terminal, generate English from the Japanese reference.
curl -fsS http://127.0.0.1:7865/api/jobs -H 'Content-Type: application/json' \
  -d '{"text":"Good morning!","language":"en","voice":"stream","seed":876}'
```

The `/api/status` endpoint lists the supported codes and the current default and reference languages. Job details, history, and CSV export include the target language. Set `language` explicitly for other targets, such as `zh`, `ko`, `yue`, or `auto`. Requests to the fast profile accept `ja`.

## Verify a short utterance on CUDA

```bash
python tools/v5turbo_reference.py --speech-weights runtime/weights \
  --sovits-weights runtime/weights --vocoder-weights runtime/weights \
  --reference-wav runtime/reference.wav --reference-text runtime/reference.txt \
  --reference-language ja --language zh --text '你好，今天天气很好。' \
  --seeds 876 --output build/mandarin
```

The CUDA reference path uses a fixed 512-frame window and writes `build/mandarin/seed-876/local.wav`. A reference or target that does not fit the window produces a frame-length error.

## Validation

| Check | Coverage |
|---|---|
| Frontend, phonemes, and BERT tensor shapes | All 11 modes and mixed Mandarin/English |
| RK3588S streaming WebUI to 48 kHz WAV | Japanese, English, and Cantonese |
| Host CPU and RTX 3090 to 48 kHz WAV | Mandarin, Korean, and automatic Mandarin/English segmentation |

These checks used the same Ri05 Japanese reference and seed 876. The logs contain input text, platform, and sample counts. Board coverage was limited by the availability of Mandarin frontend resources and a Korean MeCab build for Python 3.14. Different reference languages and cross-language pronunciation were outside the listening evaluation. [Validation records](../benchmarks/languages.json)
