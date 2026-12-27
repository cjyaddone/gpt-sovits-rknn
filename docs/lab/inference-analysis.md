# GPT-SoVITS V5 Turbo 实测推理分析

[实验索引](../experiments.md) · [本轮数据](../../benchmarks/reference.json) · [项目首页](../../README.md)

在这次 RK3588S 实测中，**CPU 上的 GPT（S1）耗时 4.03–4.33 秒，板端四步 DiT 耗时约 3.00 秒，两项合计占参考已缓存时推理耗时的约 94%**。声码器已在 NPU 上运行，耗时 158–172 毫秒。固定角色反复说话时，优先优化 S1 和 DiT。在多个已录入的角色之间切换时，命中缓存可省去约 4.30 秒的板端参考准备。 [实测数据](../../benchmarks/reference.json)

## 1. 输入怎样变成语音

```mermaid
flowchart LR
    A[参考录音和台词] --> B[CPU 参考编码]
    T[目标台词] --> P[CPU 日语音素化]
    B --> S[CPU S1 语义生成]
    P --> S
    S --> C[CPU S2 条件编码]
    B --> C
    P --> C
    C --> D[3090 或 RK3588 四步 DiT]
    D --> V[3090 或 RK3588 声码器]
    V --> W[CPU 写出 48 kHz WAV]
```

1. **参考编码提供发音和音色信息。** 两端 CPU 都先做日语音素化，并把参考录音重采样为两路。16 kHz 音频进入 CNHuBERT，连续特征经 SoVITS 的投影和向量量化变成 255 个参考语义 token。32 kHz 音频生成线性频谱和 100 通道 Mel。参考频谱给 `ref_enc` 提取音色条件 `ge`，参考 token 和音素给 `decode_encp` 生成逐帧声学条件。这次的日语路径给 S1 传全零 BERT 特征。中文路径另有 BERT 推理，中文耗时需要单独测量。 [参考推理脚本](../../tools/v5turbo_reference.py) · [语言特征分支](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py#L212)
2. **S1 自回归地产生目标语义 token。** S1 先对参考和目标音素、参考语义 token 做一次 prefill，建立注意力的 K/V 缓存。随后每轮读取已有 K/V，计算下一 token 的 logits，采样并判断 EOS。下一轮依赖上一轮选出的 token。seed 875 和 876 在同一台词上分别生成 35 和 32 个目标 token，因此输出长度也不同。S1 的总耗时包含 prefill、逐 token 推理、采样和停止判定。 [S1 推理循环](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L816)
3. **S2 把离散 token 变成 DiT 可用的逐帧条件。** `decode_encp` 做码本查询、文本和语义融合，再用 `ge` 调制目标特征。在本次语速为 1 的设置下，35 和 32 个 token 对应 140 和 128 个目标 Mel 帧。脚本分别取对齐后参考末尾的 372 和 384 帧，拼到固定的 512 帧。CPU 将参考 Mel 和逐帧特征投影为静态条件 `condition`，形状为 `[1, 512, 1024]`，并计算四个时间嵌入供板端使用。四步共享同一份静态条件。 [声学编码器](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1359) · [条件打包](../../tools/v5turbo_reference.py) · [DiT 静态条件](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/backbones/dit.py#L135)
4. **DiT 预测速度场，Euler 更新 Mel。** 初始状态 `x` 的形状为 `[1, 100, 512]`。目标部分是按 seed 生成、乘以 0.875 的高斯噪声，参考部分在采样状态里保持为零，参考音频信息从静态条件输入。DiT 在 `t = 0、0.25、0.5、0.75` 各输出一次速度 `v`，每步执行 `x ← x + 0.25 × v`，最后取目标部分。本机用 CUDA FP32 执行单步 DiT 和 Euler 更新。板端用 RKNN FP16 跑单步图，ARM C 循环提交张量、读回速度并做 FP32 更新。Turbo 使用四步且 `CFG=0`，每轮只调用一次 DiT。 [V5 Turbo 参数](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py#L50) · [本机四步循环](../../tools/v5turbo_reference.py) · [板端四步循环](../../tools/v5turbo_dit_board.c)
5. **声码器将目标 Mel 转为波形。** 先还原 Mel 的数值尺度，再通过卷积生成器的五级上采样得到每 Mel 帧 480 个采样点。本机的生成器跑 CUDA FP32，板端走 RKNN FP16 图。CPU 最后把浮点波形写为单声道 PCM16 WAV。140 帧对应 67,200 个采样点，即 1.40 秒。 [声码器配置](../../tools/v5turbo_baseline.py) · [板端声码器](../../tools/v5turbo_vocoder_board.c)

## 2. 各阶段在哪里跑，花多少时间

测试使用同一段 9.61 秒日语参考，目标台词为「ここから始めましょう。」。本机与板端分别独立执行前端，PyTorch 均使用 4 个 CPU 线程，板端绑定 4 个 Cortex-A76 核。对每个 seed，两端的参考和目标音素、参考和目标语义 token 逐项一致，NumPy 生成的 DiT 初始噪声逐字节一致。对照脚本两端统一使用多相重采样，并约束为 512 个全部有效的帧。仓库常规路径允许最多 500 帧参考并支持长句分块，所以这组数字对应短句固定形状实验。 [测试脚本](../../tools/v5turbo_reference.py) · [V5 常规分块](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py#L51)

下表单位为 **毫秒**。两组推理数字依次为 **seed 875 / 876**。前处理包含目标台词音素化，本实验固定同一句话，故只计一次。

| 阶段 | 本机执行位置 | 本机耗时 | RK3588S 执行位置 | 板端耗时 |
|---|---|---:|---|---:|
| 音素化、读 WAV、重采样 | CPU | 166 | ARM CPU | 982 |
| CNHuBERT + VQ | CPU FP32 | 630 | ARM CPU FP32 | 2,169 |
| 参考频谱、Mel、音色与参考条件 | CPU FP32 | 347 | ARM CPU FP32 | 1,146 |
| **参考准备合计** | **CPU** | **1,143** | **ARM CPU** | **4,297** |
| **S1 语义生成** | CPU FP32 | **961 / 989** | ARM CPU FP32 | **4,332 / 4,026** |
| 目标 S2 条件、静态投影与噪声 | CPU FP32 | 92 / 116 | ARM CPU FP32 | 307 / 267 |
| **DiT 四步 + Euler** | RTX 3090 FP32 | **177 / 177** | NPU 路径的 RKNN FP16 单步图 + ARM CPU Euler | **2,998 / 3,001** |
| 声码器 | RTX 3090 FP32 | 14.9 / 14.7 | NPU 路径的 RKNN FP16 图 | 172.3 / 157.8 |
| **参考已缓存时的逐句阶段合计** |  | **1,246 / 1,296** |  | **7,809 / 7,452** |
| **逐句实时率 RTF** |  | **0.89 / 1.01** |  | **5.58 / 5.82** |

RTF 是处理耗时除以生成音频时长，越低越好。seed 875 和 876 的语音是 1.40 和 1.28 秒。把参考准备也加进去，阶段合计约为本机 **2.39–2.44 秒**、板端 **11.75–12.11 秒**。将模型留在内存后，换参考与沿用参考的差额主要来自参考编码。固定角色但换台词时，还要补计单独的目标音素化。 [分阶段原始计时](../../benchmarks/reference.json)

**计时口径。** 前端是各阶段的一次实测，两个 seed 共用同一次参考准备。GPU 的 DiT 和声码器是预热后各 5 次的中位数，板端是各 3 次的中位数。板端 DiT 约 749–750 毫秒每步，四步计时包含 RKNN 张量输入输出、速度复制和 CPU Euler 更新。声码器计时覆盖提交到读回波形。阶段合计适合定位瓶颈，服务首包延迟和落盘耗时需要另外测量。实验还记录了检查点加载，本机约 3.18 秒，板端约 10.50 秒。本机计入了 PyTorch 声码器权重加载，板端 RKNN 上下文初始化发生在 C 进程，当前未单独计时。

表里的 NPU 路径指该模型经 RKNN C Runtime 提交给板端，逐算子的执行设备需由详细报告确认。这次 DiT 使用 Runtime 2.5.0，声码器使用 2.3.2，驱动为 0.9.8。声码器的调用中位数与 Runtime 报告的运行时长相差约 0.3 毫秒。若要找声码器耗时，优先看图内部的算子和回退。 [运行版本](../../benchmarks/reference.json)

## 3. 怎样用同 seed 实验定位误差

| 对照项 | Seed 875 | Seed 876 |
|---|---:|---:|
| 两端静态条件的相对 RMSE | 7.35 × 10⁻⁶ | 7.31 × 10⁻⁶ |
| 四步后目标 Mel 的相对 RMSE | 2.30% | 2.03% |
| 两端完整输出波形的相对 RMSE | 58.02% | 44.85% |
| 两端声码器共用本机 Mel 时，波形相对 RMSE | 1.64% | 4.42% |
| 两端声码器共用板端 Mel 时，波形相对 RMSE | 1.83% | 1.99% |
| 本机声码器改用板端 Mel 后，相对本机原波形的 RMSE | 58.34% | 44.04% |

相对 RMSE 是误差的均方根除以参考信号的均方根。交换 Mel 后，较大的波形差异跟随板端 Mel，说明声学结果是这两个样本的主要差异来源。波形误差对相位和样本对齐很敏感，吞词、重复、发音和音色需要靠按句听辨或 ASR 对齐评估。下一轮查数值误差时，可以进一步固定 `condition` 和时间嵌入，把本机保存的每一步 `x` 逐个喂给板端，测单步速度误差，再跑完整四步测误差累积。 [交叉实验数据](../../benchmarks/reference.json) · [单步与闭环重放实现](../../tools/v5turbo_dit.py)

## 4. 优先优化哪里，怎么验证

### 4.1 参考侧和模型常驻

- **把参考计算移到参考录入或首次请求。** 缓存参考音素、参考语义 token、参考 Mel、参考声学条件和 `ge`，按参考录音内容、文本、语言、权重和预处理配置失效。缓存裁剪前的对齐参考数据，因为同一个角色也可能随目标长度选用不同的参考帧数。保留目标相关的静态条件构造和 S1 计算。
- **把实际服务的计时边界包起来。** 将参考缓存、模型和 RKNN 上下文放进常驻进程，用内存交接张量。测量从接收文本到 PCM 可用的时间，同时记录各阶段、峰值内存和首次加载。保留分阶段脚本用于复现数值。

### 4.2 S1 优先做 CPU 优化，再评估 NPU

- **先拆开 prefill 和逐 token decode。** 在板端分别记录 prefill 毫秒数、每 token 解码毫秒数、生成的 token 数及采样耗时。对照线程数、核绑定和短长文本。同一轮先固定采样前缀比较 logits，再打开真实采样检查 token 轨迹和 EOS。参考语义前缀在 prefill 中可见目标音素，跨台词复用整份 K/V 前要检查注意力依赖。
- **测固定容量 K/V 缓冲区。** 当前逐层 decode 用 `torch.cat` 把新 K/V 追加到历史序列。可试预分配后按位置写入，只给注意力读取有效区间。先用相同提示和 token 序列验证位置、mask 与 logits，再测耗时和峰值内存。有了 ARM CPU 对照，再分别导出 prefill 和单 token decode。若尝试 NPU，重点量每 token 的调度、同步和 K/V 搬运，并保留 CPU 采样和 EOS 作为对照。 [当前 K/V 追加](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L176) · [仓库的 S1 ONNX 拆分](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/onnx_export.py#L102)

### 4.3 DiT 先看耗时构成，再改变图和精度

- **分开计时和逐算子采样。** 将单步拆成输入提交、运行和读回。以现有 RKNN 2.5.0 整图为基线，在独立的逐算子采样中查看注意力、FFN、布局转换及回退，记录实际设备和精度。当前每步重复提交约 2 MiB 的 FP32 静态条件，也会读回速度。可以试用常驻的输入输出缓冲区，按报告的布局和步幅绑定，实测减少的 CPU 搬运时间。 [当前 C 调用](../../tools/v5turbo_dit_board.c) · [Rockchip RKNN C API](https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)
- **先测更短的固定帧长桶和混合 INT8。** 用同一批台词和参考分别测试编译帧长和参考截短。比较编译帧长时固定有效内容与位置，验证 padding 的注意力 mask 和卷积位置编码。当前导出省略了 mask，因为 512 帧全部有效。参考截短另测速度与音色。量化先用真实的四步轨迹校准，按 FFN、Q/K/V 与输出投影逐组比较实际落点、目标 Mel 和听辨结果，优先尝试让 Softmax、归一化和积分状态保持浮点。 [当前全有效帧导出](../../tools/v5turbo_dit.py) · [量化实验顺序](plan.md)
- **给线性注意力单独做实验。** 对同宽、同帧长的注意力子图测端侧延迟，先确认注意力值得改。现有 DiT 有 22 层、宽度 1024，FFN 和 QKV 投影也消耗算力。改变注意力形式会改变速度场，子图速度达标后再用原 Turbo 的四步轨迹做蒸馏和听辨。 [DiT 配置](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1312) · [线性注意力实验计划](plan.md)

### 4.4 目标条件和声码器的优化时机

目标条件耗时 267–307 毫秒，可以先分开量 `decode_encp`、条件投影和噪声准备，再决定迁哪些算子。声码器的 RTF 约 0.123，对当前单句总延迟的贡献约 2%。等主要瓶颈下降后，再根据实测权衡转置卷积的 CPU 回退、固定长度模型的数量和部署开销。之前的 200 帧声码器逐层采样观察到了两处转置卷积 padding 在 CPU 上执行，具体到 128 和 140 帧的图需要重新采样确认。 [200 帧逐层实测](plan.md)

## 5. 从阶段耗时估算收益

以 seed 875 的板端 7.81 秒为例，下表只将指定阶段耗时减半，其余实测项保持原值。可用它估算实验优先级，真实加速要跑完整链路复测。

| 假设 | 节省 | 逐句阶段合计 |
|---|---:|---:|
| S1 耗时减半 | 2.17 秒 | 5.64 秒 |
| DiT 耗时减半 | 1.50 秒 | 6.31 秒 |
| 声码器耗时减半 | 0.09 秒 | 7.72 秒 |
| S1、DiT 都减半 | 3.67 秒 | 4.14 秒 |

本轮只有一句日语和两个 seed。后续对比可固定一批短句、长句、易漏词台词和多段参考，至少记录冷启动、参考缓存命中、首个可用 PCM 的延迟、完整请求的 P50/P95、RTF、峰值内存与漏词率。每次只改一处，按 **参考缓存与计时 → S1 prefill/decode 拆分 → DiT 逐层分析与混合 INT8 → 端到端复测** 推进。 [RK3588 迁移计划](plan.md)
