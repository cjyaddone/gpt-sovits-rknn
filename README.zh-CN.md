![GPT-SoVITS RKNN · RK3588S 离线语音合成](assets/hero.svg)

<p align="center">
  <strong>中文</strong>　·　<a href="README.md">English</a>　·　<a href="docs/deployment.zh-CN.md">上板指南</a>　·　<a href="docs/experiments.zh-CN.md">实验索引</a>　·　<a href="benchmarks/README.zh-CN.md">实测数据</a>
</p>

# GPT-SoVITS 在 RK3588S 上的端侧推理

把 GPT-SoVITS V5 Turbo 的多语言语音合成链路从 RTX 3090 迁移到 8 GB 的 RK3588S。参考录音、文本前端、语义生成和波形合成都在板上处理。浏览器接收 48 kHz PCM 音频，合成结束后可下载 WAV。

**普通话 · English · 日本語 · 한국어 · 粵語**　流式版支持上游的 11 种语言模式，可自动分段，也可分别指定参考录音和目标文本的语言。[多语言配置与示例](docs/languages.zh-CN.md)

| 使用场景 | 关键结果 | 板端配置 |
|---|---|---|
| **交互式朗读** | 浏览器起播中位数 **2.76 秒**，预热后 **6/6** 次低于 3 秒 | ARM 自回归 S1 · 22 层 DiT · 三核 NPU 流水线 |
| **整段生成** | 生成 10 秒音频的中位耗时 **7.31 → 4.41 秒**，RTF **0.441** | 日语 Masked S1 · 11 层两步 DiT · RKNN WaveNet · 混合声码器窗口 |

两行均为日语实测。流式计时从提交文本到 Chromium 的 Web Audio 输出时钟到达首个音频片段，包含传输和缓冲。整段测试使用两组文本与参考录音，每组重复三次，五种配置共 30 次。两组均为预热后、单请求运行。[测量方法与边界](benchmarks/README.zh-CN.md)

## 一条语音，两种执行方式

```mermaid
flowchart LR
    T["多语言文本"] --> P["分段与音素转换"]
    P --> Z["普通话 BERT / 其他语言零特征"]
    Z --> A["ARM · AR S1<br/>INT8 点积 + KV 缓存"]
    P -->|日语| B["NPU · Masked S1<br/>时长预测 + 4 轮解码"]
    R["参考音频与原文"] --> C["参考特征缓存"]
    C --> A & B
    A --> S["S2 条件编码<br/>ARM + RKNN WaveNet"]
    B --> S
    S --> D["DiT<br/>生成 Mel"]
    D --> V["Vocoder<br/>48 kHz PCM"]
    V --> W["Web Audio / WAV"]
    style A fill:#d4f6ea,stroke:#16836a,color:#063d35
    style B fill:#ffedcd,stroke:#ba802a,color:#573909
```

**流式版**保留原始 S1 的提示编码和采样逻辑。Cortex-A76 执行逐行 INT8 点积，NPU 在上一段生成波形时开始处理下一段。首段取 44 个语义码，后续取 50 个，按播放余量选用 2–4 步。实测 13.08 秒长段的 RTF 中位数为 **0.901**。另两轮本机 HTTP 测试的首段 PCM 中位数分别为 2.53 和 2.54 秒，18 次请求的流式 PCM 均与各自保存的 WAV 数据逐字节一致。[流式调度](tools/v5turbo_stream.py) · [ARM 内核](tools/v5turbo_ar_arm.c) · [原图实测](benchmarks/stream.json) · [重新编译后复测](benchmarks/stream-rebuild.json)

**快速版**让学生模型先预测音素时长，再并行生成语义码。将语义阶段缩短到约 0.2 秒后，DiT 成了长句的主要耗时来源。对自然生成 10 秒语音的两组输入分别测试减少采样步数、压缩网络深度和迁移卷积，端到端中位耗时降低 **39.6%**。[声学实验](docs/lab/acoustic-round.md) · [10 秒实测](benchmarks/ten/) · [复测脚本](scripts/measure-ten.py)

![实测生成 10 秒语音，基线 7.31 秒，组合优化 4.41 秒。独立流式版起播中位数 2.76 秒](assets/latency.svg)

左图比较完整生成 10 秒音频的时间。右侧用相同文本测量流式 AR 的浏览器起播时间，音频自然长度为 9.84 和 10.32 秒。两项指标的模型、参考录音配置和计时终点不同。[浏览器实测](benchmarks/playback.json) · [起播测量脚本](scripts/measure-playback.cjs)

## 哪些优化值得保留

| 工程问题 | 实现与验证 | 结果 |
|---|---|---|
| 每生成一个 token 都要搬动历史 K/V | [原生 FP16 缓冲区、按头布局、消除长序列拼接](docs/lab/s1-cache-layout-results.md) | RKNN 增量解码 P50 从 117.3 降至 **59.2 ms/token** |
| 非自回归模型读长句时漏词 | [按实际分句重建训练集，加入边界监督与时长扰动](docs/lab/s1-independent.md) | 板端 8 个请求中，音素删除从 62 降至 **5** |
| S2 的 WaveNet 占用大核 | [把一维卷积表示为二维图，每侧保留 16 帧上下文](tools/v5turbo_wavenet.py) | 固定 1,912 帧，1.268 降至 **0.180 秒** |
| 声码器尾窗有大量填充 | [按覆盖长度和调用代价组合 136 / 408 帧窗口](tools/v5turbo_s1_long.py) | 同一份 19.88 秒 Mel，耗时下降 **11.2%**，PCM 一致 |
| 编译成功却产生异常音频 | [固定 Mel 重放，比较频谱、波形和 ASR](docs/lab/vocoder-quality.md) | 淘汰数值异常的 512 帧图及变慢的多相实现 |

各行测试对象和输入不同，局部加速比不能相乘。RKNN 自回归解码是单独的实验，流式服务使用 ARM 解码。

### 速度之外还要看漏词

另一次长句测试使用了 988 个目标音素。快速版组合的 ASR 音素错误率从 6.68% 降至 4.45%，但删除由 3 个增至 6 个。22 层一步蒸馏仅出现 1 个删除，耗时 8.82 秒。对漏读敏感的应用值得单独评估这条路线。小样本 ASR 和声纹指标无法判定金属音或自然度。[盲听记录](docs/lab/blind-review.md) · [全部实验与未采用方案](docs/experiments.zh-CN.md)

## 快速验证

仅需 Python 3.11+，在仓库根目录运行以下命令即可从 JSON 复算表格并验证数据、链接和服务逻辑。

```bash
python scripts/report.py
python -m unittest discover -s tests -v
```

安装 Node.js 后可用 `bash scripts/verify.sh` 一次执行上述检查及 JavaScript、Shell 语法检查。

要实际合成语音，请按[部署指南](docs/deployment.zh-CN.md)准备上游源码、权重与参考音频。建议从通用流式版开始，它可以直接使用 V5 Turbo 底模。快速版需要自行训练的 S1 与 DiT 学生模型。目前的 D 学生仅适用于日语。仓库不包含模型权重、语音数据、编译产物或个人服务记录。

## WebUI

流式界面默认选择英语并保留上次选择。支持单推理队列、实时播放、WAV 下载、任务历史、分阶段耗时、P50 / P95 和 CSV 导出。下图为语言前端预热后的一次英语流式请求，图中首段时间来自服务端。

![RK3588S 流式 WebUI，英语输入、语音播放与分阶段耗时](assets/webui-stream.png)

[日语快速版界面](assets/webui.png) · [多语言验证记录](benchmarks/languages.json)

[服务端](tools/v5turbo_webui.py) · [浏览器播放](tools/v5turbo_webui_static/app.js) · [系统服务](scripts/gpt-sovits-rknn.service) · [流式测试](scripts/measure-stream.py)

## 项目来源

基于 [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/6d51ffceafbf240145619af4c92408a6e54b7924) 的独立端侧适配项目。这里提供图导出、ARM / RKNN 执行代码、蒸馏实验、评测工具及服务实现。上游模型架构和预训练权重归原项目及各自作者所有。

[MIT License](LICENSE) · [来源、依赖与数据说明](NOTICE.md)
