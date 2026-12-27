# V5 Turbo S1 上板实验与 RKLLM 适配

[实验索引](../experiments.md) · [本轮数据](../../benchmarks/s1.json) · [项目首页](../../README.md)

已用原有 `s1v3.ckpt` 把 S1 的 prefill 和逐 token 解码编译成 RKNN FP16，在 RK3588S 上跑通整个自回归循环。**Prefill 从 ARM CPU 的 791–834 ms 降到 RKNN 的 605 ms。逐 token 解码移到现有 RKNN 图后变慢，两个 seed 中有一个的 token 轨迹发生分歧。** 主要工程问题是怎样让解码 K/V 常驻，以及怎样保留 S1 特有的注意力与采样语义。 [汇总数据](../../benchmarks/s1.json)

## 1. S1 是哪部分 GPT

这里的 GPT 是 Text-to-Semantic 自回归解码器。实际测试权重有 24 层、隐藏维 512、16 个注意力头和 FFN 宽度 2048，约 7,761 万参数。S1 读入参考与目标音素、文本特征和参考语义 token，输出 0–1023 的音频语义码，EOS 为 1024。S2 消费这些语义码生成声学条件，DiT 与声码器沿用上一轮的部署。 [源码](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L260)

- **Prefill。** 将参考和目标的 148 个音素位置与 255 个参考语义位置拼成 403 个输入位置。音素段内部可双向注意，参考语义段可读全部音素与到当前位置为止的语义码。一次执行 24 层，得到最后一个隐藏向量与各层历史 K/V。第一个目标 token 由这个隐藏向量经输出头和采样得到。
- **Decode。** 将刚得到的目标 token 转成带位置编码的向量，通过 24 层并读取 K/V，再输出下一个 token 所需的隐藏向量。本轮的目标句分别用了 35 和 32 次 decode 调用，调用计数含用于停止判定的计算。每轮只需为各层新增一个位置的 K/V，却要读前面的有效位置。
- **CPU 端保留的逻辑。** 音素与语义使用两套 embedding，音素侧还有 BERT 投影，两段分别加正弦位置编码。测试代码继续使用原版输出头、top-k／top-p、重复惩罚、前段 EOS 限制与停止判定。两种 RKNN 子图都复用预训练权重。 [原版 prefill 与采样](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L836) · [位置编码](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/modules/embedding.py#L36) · [本次导出与重放脚本](../../tools/v5turbo_s1.py)

## 2. 板上测了什么

复用上一轮日语参考和目标句的真实 token，seed 875 和 876 共享同一个 403 位置的 prompt。模型导出先在本机核对 ONNX 与原始 PyTorch 的隐藏向量和 K/V。板端沿用 4 个 Cortex-A76 核及 RKNN 2.5.0、驱动 0.9.8。 [前次完整语音实验](inference-analysis.md) · [板端测试程序](../../tools/v5turbo_s1_board.c)

| 阶段 | ARM CPU | RKNN FP16 实测 |
|---|---:|---:|
| Prompt prefill，403 位置 | 791–834 ms | 605 ms，预热后 5 次 P50 |
| 单 token decode | 88–90 ms | 378 ms，固定输入预热后 10 次 P50 |
| 单 token 的输入提交 | 由 PyTorch 管理历史 K/V | 182 ms，普通 `rknn_inputs_set` |
| 单 token 的运行调用 | 同上 | 186 ms，`rknn_run` 调用墙钟时间 |

CPU 数据取自同一轮对照，prefill 是单次测量，decode 是一句内各 token 的中位数。RKNN 列包含输入提交、运行和读回，可用来比较这个原型的调用成本。输入提交与运行调用分别取中位数。上下文初始化单测约为 prefill 341 ms、decode 502 ms。

**Prefill 可以先独立迁移。** 两个 seed 接回 CPU 解码时，35 和 32 个目标 token 都与原版逐项相同。板端首个 logits 的 top-1 相同，最大绝对差约 0.027。迁移 prefill 的计算阶段可省约 0.19–0.23 秒。它仍要一次性读回约 37.8 MiB 的 FP32 隐藏向量与 K/V，读回中位数约 36 ms。

**现有 decode 的瓶颈与 cache 布局直接相关。** 为编译固定形状，原型给 24 层各保留 448 个 K/V 位置，运行时通过 mask 限定有效历史。每步只返回新位置的 K/V 和隐藏向量，约 98 KiB，却提交约 42 MiB 的 FP32 输入。即使理想化地移除这次输入提交，单看当前约 186 ms 的运行调用也高于 CPU 的约 88 ms。固定的首个 decode 样本 top-1 一致，logits 最大绝对差约 0.020。后续需要同时改 K/V 复用和 decode 图的算子效率。

**把 RKNN decode 接回原始采样器后的整段结果。** 403 位置的板端 prefill 结果可供两个 seed 共用。在循环内复用已初始化的 RKNN decode 上下文，每轮由 CPU 更新缓存的新位置并调用原始采样。seed 875 的第 3 个 token 首次产生分歧，CPU 为 114，NPU 路径为 699。seed 876 的 32 个 token 全部一致。输出长度在这两个 seed 上都相同，发音和吞词需要再接 S2、DiT 对同一批语料听辨。

| S1 路径 | Seed 875 | Seed 876 |
|---|---:|---:|
| CPU prefill + CPU decode | 3.99 秒 | 3.75 秒 |
| RKNN prefill + CPU decode | 3.76 秒 | 3.51 秒 |
| RKNN prefill + RKNN decode | 12.16 秒 | 10.85 秒 |

后两行是 RKNN prefill 的 P50 加这一次重放时间。该统计覆盖 S1 模型阶段，不含上下文初始化、探针落盘、参考 HuBERT 或后续 S2。原始循环的 RKNN decode 中位数为 317–343 ms/token。 [合计与 token 分歧位置](../../benchmarks/s1.json)

## 3. 参考 RKLLM 时，先验证哪些兼容性

RKLLM 提供从 Hugging Face 模型构建 `.rkllm` 的工具，并在 Runtime 里管理 prefill、decode、K/V 与采样。其 Linux C API 支持直接传 token 或 embedding、读 logits 或最后一层隐藏向量，并分别报告 prefill 和生成耗时。实板实验用的是通用 RKNN Toolkit2 的 `.rknn` 图。RKLLM 的价值是验证能否将 S1 接进一条更高效的常驻自回归路径。 [RKLLM SDK](https://github.com/airockchip/rknn-llm) · [Linux C API](https://raw.githubusercontent.com/airockchip/rknn-llm/main/rkllm-runtime/Linux/librkllm_api/include/rkllm.h)

| 必须保留 | 可从 RKLLM 借用的接口 | GPT-SoVITS S1 的适配难点 |
|---|---|---|
| 两套 embedding 与音频码本输出 | `RKLLM_INPUT_EMBED`、自定义 embedding 回调、隐藏向量或 logits 输出 | 在 CPU 生成 512 维混合输入。音素表与音频码表用途不同，生成输出必须交给 SoVITS 的原有码本。 |
| S1 的 Transformer 数学 | `load_huggingface(..., custom_config=...)` 支持映射层名，官方配置示例亦有 post-norm 字段 | 核对带偏置的融合 QKV、ReLU FFN、带均值中心化的 post-LayerNorm、关闭或绕开内部 RoPE 的方式。官方 demo 的计算路径使用 `RMSNorm` 和 RoPE，字段能映射时仍需逐层核对实际计算。 |
| 混合 prefill 注意力 mask | 官方公开输入有 token、embedding、位置 ID | 本次核对的 Linux 公开 `RKLLMInput` 结构没有通用的二维自注意力 mask 字段。外部位置 ID 指定的是 RoPE 位置。需要确认自定义转换是否能表达音素双向、语义因果的 mask，以及 prefill、缓存和 decode 是否能继续同一套状态。 |
| 原版采样与 EOS | `RKLLM_INFER_GET_LOGITS` 便于在 CPU 重放采样 | 验证逐步读取 logits 后还能延续原有 K/V。复用原采样、重复惩罚范围、EOS 屏蔽和停止条件，使用固定 token 前缀比较 logits，再用相同 seed 比较完整 token。 |
| 常驻 K/V 与模型 | Runtime 的会话、cache 和清理接口 | Prompt 的参考语义位置会看目标音素，换台词时要先核对可复用的前缀。两个 RKNN 子图约为 163 MiB 和 176 MiB，分别持有权重。实际内存还要测 Runtime 工作区、K/V 和与 DiT 共存的峰值。 |

官方 custom demo 给出了层名映射示例。建议用同一条 403 位置的输入作为 RKLLM 适配的第一道验收，检查可见性、首个 logits、任意位置的 K/V 行为和下一个 token。这一轮没有构建 S1 的 `.rkllm` 模型，直接兼容性仍待验证。 [官方自定义配置](https://raw.githubusercontent.com/airockchip/rknn-llm/main/rkllm-toolkit/examples/config_custom.json) · [自定义模型参考实现](https://raw.githubusercontent.com/airockchip/rknn-llm/main/rkllm-toolkit/examples/custom_demo/modeling_custom.py)

## 4. 下一轮优先顺序

1. **保留 CPU decode 作为服务基线。** 预填充用 RKNN，CPU 跑原版 decode、采样和 EOS。把 403 长度及固定 mask 的实验拓展到真实短长句，比较多组 prompt，并验证常驻上下文后的小幅实际收益。
2. **先做状态常驻，再比较完整 decode。** 先查 RKNN 的 native layout、stride 与数据类型，尝试持久化 I/O 缓冲区，并按位置更新新 K/V。再拆分单 token 的线性投影、注意力、归一化及布局转换，定位运行调用约 186 ms 的来源。采样留 CPU 时，每步理想边界只需输入一个 512 维向量，返回一个隐藏向量或一组 logits，K/V 由设备侧存储。 [Rockchip RKNN C API](https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)
3. **用 RKLLM 的能力验证决定迁移路线。** 如果能表达 S1 的 mask 与层结构，再测试自定义转换、状态续接和外部采样。如果这些条件卡住，继续走 RKNN prefill 加优化后的 ARM decode，并保留 S1 的语义码协议。按固定前缀 logits、同 seed 全序列、独立语料的漏词率与整句时延逐级验证。通过浮点基线以后再做量化。
