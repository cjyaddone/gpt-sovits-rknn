# V5 Turbo S1 的两种非自回归 Student

[实验索引](../experiments.md) · [本轮数据](../../benchmarks/s1-students.json) · [项目首页](../../README.md)

## 怎样替换 S1

两版 Student 输入 V5 日语音素和参考语义码。输出沿用原 S1 的 1024 项 VQ 码本，张量为 `[1, 1, T]`，可以直接送进 `S2.decode_encp`。语义帧率为 25 Hz，每个 token 对应 V5 Turbo 的 4 帧 Mel。两版都通过时长预测确定 `T`。S2、DiT 和声码器用冻结的原始权重。

- **FastSpeech2-style One-pass**。两层文本 FFT 编码器生成音素状态，参考码经 embedding 与平均池化加入条件。时长头预测每个音素的时长，长度调节器把音素状态展开到语义帧，再由四层双向 FFT 解码器一次输出全部 token。实验只采用时长调节和并行解码。 [FastSpeech 2](https://arxiv.org/abs/2006.04558)
- **MaskGCT-style Masked**。沿用同样的文本编码和时长调节。训练时按余弦日程遮盖目标码，部分样本全遮盖，仅对遮盖位置计算分类损失。推理以全 MASK 开始，各轮并行预测剩余位置，优先提交置信度高的码，最后一轮填完。验证 1、2、4、8 轮。本文借鉴 MaskGCT 的 text-to-semantic 生成，声学阶段接原版 V5 Turbo。 [MaskGCT](https://arxiv.org/abs/2409.00750)

两版均为 192 维、4 个注意力头。One-pass 为 4.27M 参数，Masked 为 4.47M 参数，参数差主要来自 Masked 的目标码 embedding。时长头共用相同结构和损失，各模型分别训练。 [模型实现](../../tools/v5turbo_s1_student.py)

## 蒸馏与公平对照

从 Tatoeba 日语导出中取样，以 `Ri05_06_010.wav` 的语义 prompt 作为同一参考，由冻结的原 S1 用 greedy 生成标签。训练池抽取 6,144 句，筛去到达 127 个 token 上限的 630 句后得到 **5,514 条**，合计 332,165 个语义码，约 3.69 小时语义时长。另有 59 条验证句用于选 checkpoint。语料记录保留原句 ID 与作者，文本导出的授权为 CC BY 2.0 FR。 [Tatoeba 数据下载与授权](https://tatoeba.org/en/downloads)

两版共用时长伪标签。对老师的语义码用冻结 S2 的 MRTE 文本交叉注意力取分数，加近对角先验，在 50 Hz 上求单调路径，再按 25 Hz 统计每个音素分到多少帧。每句时长之和严格等于老师的码长。训练时按 50% 概率在伪时长和预测时长之间切换，解码训练的目标总长度固定为老师长度。这个对齐属于伪监督。 [蒸馏与对齐代码](../../tools/v5turbo_s1_student_data.py)

每版在 RTX 3090 训练 3,600 更新步，用验证集的固定长度码匹配率选择 checkpoint。质量对照统一使用固定参考、随机噪声 seed 876、512 帧四步 DiT 和同一声码器。语音测试用 9 条与训练、验证集音素序列去重的独立文本，再加 3 条单独预留的诊断台词。预测长度、固定老师总长度两种模式用于区分时长误差和语义解码误差。

## 音素错误率与时长

以下为 Whisper Japanese 转写经过日语音素归一化的结果。PER 按整组音素数加权，12 句合计 362 个目标音素。老师和 Student 均通过同一声学链路生成 WAV。Student 在主表使用预测总长度。

| S1 | 12 句 PER | 音素删除数 | 9 条独立句 PER | 对参考音频 WavLM 余弦均值 |
|---|---:|---:|---:|---:|
| 自回归老师，greedy | 1.7% | 1 | 1.5% | 0.917 |
| One-pass | 14.1% | 22 | 12.8% | 0.901 |
| Masked 1 轮 | 9.1% | 9 | 9.0% | 0.910 |
| Masked 2 轮 | 10.8% | 9 | 12.0% | 0.906 |
| Masked 4 轮 | **6.6%** | **4** | **7.9%** | 0.905 |
| Masked 8 轮 | 5.5% | 4 | 6.0% | 0.914 |

Masked 四轮把 One-pass 的 51 处音素错误降到 24 处。八轮再少 4 处，短句的转写也出现 1 处错误，说明增加轮次的收益会随句子变化。独立 9 句的预测码长平均绝对误差分别为 One-pass 的 3.33 帧和 Masked 的 3.56 帧，按 25 Hz 约为 133 和 142 ms。固定老师总长度后，12 句的 PER 分别是 16.9% 和 13.5%（Masked 四轮）。该干预仍使用预测的音素时长比例，改变总帧数也会改变音素边界与 DiT 目标窗口。在这组试验里，提供老师总长度后仍有明显的内容错误。

固定老师总长度时，9 条独立句的逐位码匹配率为 One-pass 23.4%、Masked 四轮 24.7%、Masked 八轮 23.0%。逐位匹配测量与老师实际选码的相似性，PER 测量最终语音转写的内容，八轮的两个指标变化方向不同。质量结论对应单参考声线与日语短句的蒸馏实验。

## RK3588S 实测速度

板端使用 4 个 Cortex-A76，Batch 1。每组预热 3 次、计时 12 次，测量从音素和参考码到整段语义码返回的时间。短句 NPU 使用 64 位置桶，另外两句使用 128 位置桶。CPU 栏按实际预测长度执行。数值是请求耗时 P50，单位为毫秒。

| S1 | 短句 ARM | 短句 NPU | 新句 ARM | 新句 NPU | 长句 ARM | 长句 NPU |
|---|---:|---:|---:|---:|---:|---:|
| One-pass | 14.0 | **7.5** | 18.7 | 10.0 | 23.6 | 10.9 |
| Masked 1 轮 | 14.4 | 7.6 | 19.1 | 10.3 | 22.6 | 11.0 |
| Masked 2 轮 | 22.9 | 10.1 | 30.6 | 14.8 | 37.7 | 15.7 |
| Masked 4 轮 | 40.0 | **14.9** | 54.5 | 23.9 | 68.1 | 24.5 |
| Masked 8 轮 | 75.4 | 24.7 | 103.6 | 40.1 | 130.1 | 45.6 |

One-pass 和 Masked 四轮都固定输出 35 个码时，短句 NPU 耗时为 7.22 和 14.37 ms。训练后的 RKNN 图首轮 logits 相对 ARM FP32 的相对 RMSE 为 0.34–0.60%，有效位 top-1 一致率为 97.1–100%。当前每轮由 ARM 读取完整 logits，其中 64 和 128 位置图分别返回 256 和 512 KiB。

短句实际接回板端 384 帧两步 DiT，每版预热一次并计时三次。One-pass 的 S1 与首个 PCM P50 为 **8.25 ms / 1.527 s**，Masked 四轮为 **16.17 ms / 1.520 s**，音频时长分别为 1.40 和 1.36 秒。上一轮同台词、同 DiT 桶步数的自回归基线为 **2.66 s / 4.15 s**，音频为 1.28 秒。两条 Student 板端音频的 ASR 都输出了完整台词。整链时间现在主要由约 1.10 秒的 DiT、约 0.24 秒的 S2 条件构建和约 0.17 秒的声码器组成。 [上一轮 AR 基线](dit-buckets.md)

## 复现入口

1. `tools/v5turbo_s1_student_data.py distill` 接收老师、固定参考 token 夹具和 Tatoeba 日语详细 TSV 压缩包。`align` 对语义标签计算音素时长。
2. 分别执行 `tools/v5turbo_s1_student_run.py train --mode onepass` 和 `--mode masked`。用 `validate` 对比固定长度码匹配及长度误差，用 `synth` 通过冻结 S2 生成对照 WAV。 [训练与评估入口](../../tools/v5turbo_s1_student_run.py)
3. `tools/v5turbo_s1_student_rknn.py` 按 64 或 128 个语义位置导出解码图，校验 ONNX Runtime 数值后用 RKNN Toolkit2 2.5.0 编译 FP16。板端 `bench` 可指定 `--rknn-library` 和 `--rknn-models`。文本编码、时长预测、长度调节和置信度排序跑 ARM，语义解码图跑 NPU。 [RKNN 导出及绑定](../../tools/v5turbo_s1_student_rknn.py)
4. 整链入口 `tools/v5turbo_integrated.py --backend student` 指定 checkpoint 与可选的 RKNN Student 图。预载与输出 Mel 长度匹配的声码器，按上一轮的方式选 DiT 桶与步数。 [板端整链入口](../../tools/v5turbo_integrated.py)
