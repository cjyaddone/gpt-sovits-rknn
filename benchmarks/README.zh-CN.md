# 如何读这些数据

[返回项目](../README.zh-CN.md) · [实验地图](../docs/experiments.zh-CN.md) · [实板复测](../docs/deployment.zh-CN.md) · [English](README.md)

在仓库根目录运行 `python scripts/report.py`，只需 Python 标准库。运行 `python scripts/plot.py` 可重画首页的 10 秒对照图。所有耗时都受模型、参考语音、输入、线程和后台负载影响。

## 浏览器起播 · 首页图表右侧

[原始记录](playback.json)使用 [Playwright 脚本](../scripts/measure-playback.cjs)在工作站无头 Chromium 上通过 SSH 端口转发访问 RK3588S 的流式 WebUI。固定 Ri05、日语、种子 876，输入与左图相同的 [museum 和 atelier](../scripts/ten-inputs.json)。AR 自然生成 9.84 和 10.32 秒的语音。每段先预热一次，随后交替各测三次。预热的两次起播分别为 3.35 和 2.77 秒。预热后 6 次起播中位数 **2.76 秒**，范围 2.70–2.77 秒。

从表单提交事件开始计时，记录首个 AudioBufferSourceNode 的计划起点。定时读取 AudioContext.getOutputTimestamp()，待输出时钟越过起点后，按时间戳回推首个样本的输出时刻。该口径包含请求提交、排队、推理、传输、浏览器调度以及约 50 ms 初始缓冲。测量止于浏览器的虚拟音频输出，不涵盖实体扬声器或声学传播，也未剔除句首静音。页面内的实时提示只根据计划时间估算。完整生成和起播属于两个不同模型的独立实验。

在工作站安装 Playwright 与 Chromium，启动处于空闲状态的流式服务并建立[本地端口转发](../docs/deployment.zh-CN.md)后执行。新结果默认存入 `build/`。

```bash
npm install --prefix build/browser playwright
export NODE_PATH="$PWD/build/browser/node_modules"
build/browser/node_modules/.bin/playwright install chromium
node scripts/measure-playback.cjs http://127.0.0.1:7865
```

## 流式首段 · 板端 HTTP

[9 条请求](stream.json)来自 RK3588S 8 GB 上的通用底模，参考音频 Ri05，种子 876，绑定 CPU 4–7。另一个驻留的推理服务处于空闲状态。服务加载完成后先跑一条短句，再按短句、普通句、长段的顺序串行执行三轮。测试文本和 HTTP 客户端见 [measure-stream.py](../scripts/measure-stream.py)。

| 文本 | 次数 | 音频时长 | HTTP 首段 P50 | 最慢首段 | 合成耗时 P50 | RTF 中位数 |
|---|---:|---:|---:|---:|---:|---:|
| short | 3 | 1.52 s | 2.10 s | 2.13 s | 2.20 s | 1.450 |
| normal | 3 | 4.56 s | 2.54 s | 2.60 s | 4.85 s | 1.065 |
| story | 3 | 13.08 s | 2.56 s | 2.59 s | 11.79 s | 0.901 |

- `first_http_ms` 从本机发起 POST 至流接口收到第一批 PCM，包含排队和建立流连接。9 次合并后中位数 2.53 s，范围 2.07–2.60 s。未测冷启动、跨网传输、浏览器解码与扬声器延时。
- `first_pcm_ms` 是服务内部生成首段的耗时。`total_ms` 是合成耗时。RTF 逐条按合成耗时除以音频时长计算，再取中位数。短句的固定开销占比高。
- `late_ms` 表示从收到首段起，后续数据抵达时间相对已收到 PCM 可播放时长的最大正差。48 kHz、单声道、16 bit 对应每秒 96,000 字节。9 次均为零，仅说明这次本机采集的供音进度充足。
- `wav_match` 逐字节比对同一任务的流与 WAV 数据段。`steps` 记录每个分段实际使用的 DiT 步数。不能用这项一致性测试推断音质。

### 从 ONNX 重新编译后的第二轮验证

按[部署指南](../docs/deployment.zh-CN.md)从通用权重重新导出的三份 ONNX 与原图逐字节一致。重新编译后的 RKNN 与原文件大小相同，哈希不同。两批图均在同一设备上实际执行。表格按轮次分开统计。

| 运行图 | 请求数 | HTTP 首段中位数 | 首段范围 | 最大供音延迟 | 流与本次 WAV 一致 |
|---|---:|---:|---:|---:|---:|
| [原图](graphs.sha256) · [数据](stream.json) | 9 | 2.53 s | 2.07–2.60 s | 0 ms | 9/9 |
| [重新编译](rebuild.sha256) · [数据](stream-rebuild.json) | 9 | 2.54 s | 2.07–2.63 s | 0 ms | 9/9 |

第二轮复用相同输入、预热流程和随机种子。所有配对任务的输出时长一致，其中一个长段因自适应调度采用了不同的步数序列。未要求两次合成的波形一致。固定输入下，[原声码器](vocoder-replay.json)与[重编译声码器](vocoder-rebuild.json)对 FP32 基准的相对 RMSE 均为 1.34%。

## 10 秒整段生成 · 首页图表

[板端脚本](../scripts/measure-ten.py)固定 D 学生、种子 876 和两个日语输入。选取 museum 的一段话搭配 Ri05，atelier 的一段话搭配 JSUT。选择标准是模型预测的自然长度正好为 250 个语义码。每次请求重新执行文本前端、S1、S2、DiT 和声码器，得到 1,000 帧 Mel、480,000 个采样点。全程未使用时长缩放、补零凑时长或音频截断。

每个变体单独加载，两个输入各预热一次后，交替串行测三轮。图中每个数取 6 次合成耗时的中位数。时间包括文本处理以及波形生成，排除模型加载、预计算参考特征、文件写入和网络传输。环境为 RK3588S 8 GB、CPU 4–7、4 线程，板上另有驻留服务。数据反映这两个输入的重复测试，独立文本数为 2。

| 实测变体 | P50 | RTF | 最快至最慢 |
|---|---:|---:|---:|
| [22 层两步](ten/control.json) | 7.31 s | 0.731 | 7.30–7.33 s |
| [22 层直接一步](ten/plain-one.json) | 5.06 s | 0.506 | 5.05–5.20 s |
| [22 层一步蒸馏](ten/full-one.json) | 5.08 s | 0.508 | 5.06–5.12 s |
| [11 层两步蒸馏](ten/half-two.json) | 5.12 s | 0.512 | 5.10–5.13 s |
| [11 层两步、NPU WaveNet、136 / 408 帧窗口](ten/combined.json) | **4.41 s** | **0.441** | 4.41–4.43 s |

按未四舍五入的中位数计算，耗时下降 **39.6%**。每次分三段生成 332、332、336 帧，组合版声码器使用 408、408、136、136 帧四个窗口。长句的窗口利用率和固定开销占比不同，因此不能按 RTF 折算出上表。

在板上准备好[快速版资源](../docs/deployment.zh-CN.md)，另将原始 512 帧两步图和 22 层一步蒸馏图放入 `runtime/s1-independent/variants/`，分别命名为 `dit-512.rknn` 和 `dit-full-one.rknn`。使用与实验相同的参考录音及 D 权重，按下列顺序运行。脚本在输出时长偏离 10 秒时停止并报告，避免混用其他时长。

```bash
for variant in combined control plain-one full-one half-two; do
  taskset -c 4-7 python scripts/measure-ten.py "$variant" --root runtime --out build/ten
done
```

## 长句回归 · 独立的质量对照

[34 条记录](acoustic-runs.json)包括较大的控制组和小规模折叠实验。此处仅取 atelier、island 两篇文本分别搭配 Ri05 和 JSUT、种子 876 的 4 组相同输入，每个变体均有这 4 组。S1 固定为 D，音频时长中位数为 19.18 s。下表的耗时是每组的中位数。

| 变体 | DiT | 端到端 | RTF | PER | 删除 |
|---|---:|---:|---:|---:|---:|
| control · 原始 22 层两步 | 7.92 s | 12.62 s | 0.664 | 6.68% | 3 |
| plain-one · 直接减为一步 | 4.20 s | 8.86 s | 0.468 | 6.98% | 5 |
| half-two · 11 层两步蒸馏 | 4.29 s | 8.91 s | 0.472 | 4.05% | 2 |
| full-one · 22 层一步蒸馏 | 4.19 s | 8.82 s | 0.467 | 5.87% | 1 |
| combined · 11 层两步、NPU WaveNet、混合窗口 | 4.27 s | 7.86 s | 0.410 | 4.45% | 6 |

37.7% 由 1 − 组合耗时中位数 / 控制组耗时中位数计算。阶段中位数之和可能与总耗时中位数不同。完整测量记录见[声学汇总](acoustic-summary.json)。

PER 按 988 个目标音素汇总插入、删除和替换，包含识别器自身误差。[识别协议](asr-protocol.json)固定本地 Whisper base、日语和约 7 秒分段，保留所有异常结果。不同轮次的识别切分方法可能不同，请在同批输入内比较。

## 其余记录

- [流式模型标识](graphs.sha256)列出导出的 ONNX 和实测板上的 RKNN。权重、工具链或编译元数据发生变化都可能改变哈希，数值回归请结合[固定输入重放](vocoder-replay.json)。
- [CUDA 基线](baseline.json)、[参考编码](reference.json)、[FP32 对照](fp32.json)和 [DiT 固定长度](dit-buckets.json)用于定位误差。
- [S1 解码](s1.json)、[缓存布局](s1-layout.json)、[学生模型](s1-students.json)、[长句](s1-long.json)与[独立分句](s1-independent.json)对应不同阶段。各轮的结论和适用条件见[实验地图](../docs/experiments.zh-CN.md)。
- [11 层两步](dit-half-two.json)、[22 层一步](dit-full-one.json)和[声码器窗口](vocoder-windows.json)记录训练或局部测试。数据已去除机器路径与私有输入。此处可以复算统计量，重新训练、识别和听评需另备数据与模型。
