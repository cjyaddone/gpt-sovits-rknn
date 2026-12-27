# 多语言合成 · Multilingual inference

[首页](../README.zh-CN.md) · [部署](deployment.zh-CN.md) · [上游前端](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py) · [端侧实现](../tools/v5turbo_languages.py) · [English](languages.md)

通用流式版复用同一套 S1、DiT、WaveNet 和声码器。参考语言决定如何解释录音原文，目标语言决定如何发音。两者可以不同。对于中日共用汉字，指定语言比自动判断更稳妥。

**Use the base streaming profile for multilingual inference.** Set the transcript language with `--reference-language`. Choose the target language in the WebUI or the JSON request. The streaming WebUI and API default to English (`en`). The browser remembers your previous choice. The reference transcript defaults to Japanese (`ja`) to match the benchmark recording. For an English transcript, pass `--reference-language en`. Use a permitted voice recording, its matching transcript and local dictionaries. The fast D checkpoint was trained on Japanese only.

| 目标语言 / Target | 代码 | 处理方式 |
|---|---|---|
| 普通话 · Mandarin | `zh` / `all_zh` | 中文 G2PW、多音字处理、1024 维 BERT 特征 |
| 粤语 · Cantonese | `yue` / `all_yue` | ToJyutping，使用粤语音素 |
| English | `en` | 英语文本规范化、词典与 G2P |
| 日本語 · Japanese | `ja` / `all_ja` | Open JTalk |
| 한국어 · Korean | `ko` / `all_ko` | G2pK、MeCab 和韩文音素 |
| 自动分段 · Automatic | `auto` / `auto_yue` | 逐段识别，后者对识别为中文的片段使用粤语 |

沿用上游的 11 个模式名。普通模式允许英文混读，`all_*` 为分段器指定默认语言，独立的英文片段仍可能读成英语。明确指定的单语文本可跳过语言检测。端侧保留自己的分句、长度限制和流式调度，标点和短句行为可能与上游不同。普通话采用倒数第三层 BERT 输出，依照 `word2ph` 展开到音素级。其他语言按上游方式提供零特征。长句切分和短句合并时，音素与特征一起移动。

## 准备离线资源

先按[部署指南](deployment.zh-CN.md)准备本地上游源码和推理依赖。以下仅列各语种额外使用的资源。在目标环境联网准备好对应架构的包、模型和词典，再切换离线模式。没有安装的语种会在请求时提示缺少依赖。

| 功能 | 额外 Python 包或文件 |
|---|---|
| 日语 | `pyopenjtalk-plus` 及本地词典 |
| 英语 | `g2p_en`、`nltk`、`inflect`、`wordsegment`。预装下列 NLTK 数据 |
| 粤语 | `cn2an`、`pypinyin`、`ToJyutping` |
| 韩语 | `jamo`、`ko_pron`、`g2pk2`、`python-mecab-ko`、`python-mecab-ko-dic`、NLTK cmudict。需匹配目标 Python 和 CPU 架构 |
| 普通话 | `cn2an`、`pypinyin`、`jieba_fast`、`opencc-python-reimplemented`、`onnxruntime`。[G2PW](https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip) 解压至 `GPT_SoVITS/text/G2PWModel/`，其中应直接包含 g2pW.onnx 和配置文件。[中文 BERT](https://huggingface.co/hfl/chinese-roberta-wwm-ext-large) 的配置、tokenizer 和权重放入 `runtime/weights/chinese-roberta-wwm-ext-large/` |
| 自动或中日韩粤与英语混读 | `jieba`、`split-lang`、`fast_langdetect`，以及所涉及语言的依赖。将 [lid.176.bin](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) 放在 `GPT_SoVITS/pretrained_models/fast_langdetect/` |

```bash
# 在安装阶段准备英语和韩语所用的数据，保留下载的 zip 和解压目录
python -m nltk.downloader -d "$HOME/nltk_data" cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng

# 在仓库根目录，设好部署指南中的 PYTHONPATH
python scripts/check-languages.py --weights runtime/weights --languages ja en yue
# 省略 --languages 将检查全部 11 个模式及中英混读
```

普通话额外加载两套大型模型。首次请求耗时和常驻内存都会增加。部署时先测目标语言的首段耗时和内存，不宜直接套用日语指标。

## WebUI 和 HTTP

```bash
python tools/v5turbo_webui.py --mode stream --reference-language ja \
  --board-root runtime --state "$HOME/.local/share/gpt-sovits-rknn"

# 另开终端，保留日语参考音频，使用英语合成
curl -fsS http://127.0.0.1:7865/api/jobs -H 'Content-Type: application/json' \
  -d '{"text":"Good morning!","language":"en","voice":"stream","seed":876}'
```

流式 WebUI 和 API 默认使用英语。参考原文仍默认为日语，如使用英语参考录音请传入 `--reference-language en`。在 WebUI 的「Language」中选择语言，点击「Try an example」可载入对应文本。API 的 `/api/status` 返回支持的语言代码、默认文本语言和参考语言，任务详情、历史及 CSV 均保留目标语言。请求中的 `language` 可改为 `zh`、`ko`、`yue` 或 `auto` 等。快速版只接受 `ja`，避免让日语学生模型处理训练分布之外的输入。

## CUDA 短句对照

```bash
python tools/v5turbo_reference.py --speech-weights runtime/weights \
  --sovits-weights runtime/weights --vocoder-weights runtime/weights \
  --reference-wav runtime/reference.wav --reference-text runtime/reference.txt \
  --reference-language ja --language zh --text '你好，今天天气很好。' \
  --seeds 876 --output build/mandarin
```

这条对照链路使用定长 512 帧，适合短句。输出位于 `build/mandarin/seed-876/local.wav`。参考录音过短或目标超出窗口时会提示帧长不匹配。

## 验证范围 · Validation

| 检查 | 本轮覆盖 |
|---|---|
| 真实前端、音素与 BERT 形状 | 全部 11 个模式及中英混读 |
| RK3588S 流式 WebUI 到 48 kHz WAV | 日语、英语、粤语 |
| 主机 CPU + RTX 3090 到 48 kHz WAV | 普通话、韩语、自动识别中英混读 |

以上请求使用同一份 Ri05 日语参考、种子 876。[验证记录](../benchmarks/languages.json)仅保存示例文本、平台和输出采样数，未分发语音。当前测试板上缺少普通话的完整前端资源和适配 Python 3.14 的韩语 MeCab 依赖。跨语种合成的口音、发音准确性和其他参考语言组合尚未做系统听评。

The RK3588S WebUI produced Japanese, English and Cantonese WAVs. Mandarin, Korean and automatic Mandarin/English segmentation were verified end-to-end on the host CPU and RTX 3090. The Japanese timing results do not predict latency for other languages.
