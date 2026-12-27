# V5 Turbo S1 Decode 三项实板实验

[实验索引](../experiments.md) · [本轮数据](../../benchmarks/s1-deep.json) · [项目首页](../../README.md)

**结果指向两处独立开销。** 持久化 FP16 I/O 把真实 403 位置样本的单 token 中位延迟从 **288.8 ms** 降到 **114.7 ms**。图内仍会按编译容量处理 K/V。把有效历史固定为 64，容量从 64 增到 448 时，持久化路径的运行耗时从 **27.5 ms** 增到 **115.4 ms**。逐算子采集显示，当前图的主要热点是布局相关算子。 [实测汇总](../../benchmarks/s1-deep.json)

## A. Decode 的运行时间花在哪里

### 固定 64 个有效历史位置，改变编译容量

四个模型复用同一组 24 层权重、同一个单 token embedding、同样的 64 个有效 K/V 位置。有效位置取真实参考状态中的一段，超出的槽位用 mask 屏蔽。这里测的是受控子图，原始 403 位置参考不适用于 64、128 或 256 的容量。四个容量的输出隐藏向量及新增 K/V 都逐元素一致。下表来自 RKNN 2.5.0、驱动 0.9.8，每个配置预热后测 11 次，单位为毫秒。 [容量导出参数](../../tools/v5turbo_s1.py) · [容量实验数据](../../benchmarks/s1-deep.json)

| 编译容量 | 有效历史 | 普通输入提交 P50 | `PERF_RUN` P50 | 普通 I/O 总 P50 | 持久化 I/O 总 P50 |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 23.6 | 27.6 | 51.5 | 27.5 |
| 128 | 64 | 47.2 | 42.2 | 89.6 | 42.4 |
| 256 | 64 | 95.4 | 68.0 | 163.1 | 65.3 |
| 448 | 64 | 182.6 | 148.4 | 338.8 | 115.4 |

即使应用层不再重复提交整块缓存，运行时间仍随编译容量增长。编译器的 448 容量算子表里，历史 QK 读取 448 个位置，Softmax 和 AV 处理 449 个位置，最后一个位置来自当前 token。这个结果说明当前静态图用 mask 屏蔽数值，随后仍执行按容量展开的注意力及布局操作。各列分别取中位数，单项中位数相加可能与总中位数略有差别。 [RKNN 性能查询接口](https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)

### 逐算子采集

在 RKNN 2.5.0 上，常规运行和 `RKNN_QUERY_PERF_RUN` 可用。开启 `RKNN_FLAG_COLLECT_PERF_MASK` 后，四个容量及一个单层探针均在第一次 `rknn_run` 收到 SIGSEGV。随后用 **配套 RKNN 2.3.2 编译器与运行库**重编并运行 24 层、448 容量图，按该版 API 要求提交 NHWC 输入，成功取得 `RKNN_QUERY_PERF_DETAIL`。2.3.2 常规单步与 CPU 的隐藏向量相对 RMSE 为 0.63%，K 和 V 为 0.79% 和 0.95%。下面的逐层时间属于这个替代版本。

| 图内阶段 | 逐算子记录合计 | 落点 |
|---|---:|---|
| Concat、Reshape、Transpose、Split | **72.29 ms，63.1%** | NPU |
| QKV 投影 | 4.39 ms | NPU |
| QKᵀ，含当前 token | 5.59 ms | NPU |
| Softmax | 4.57 ms | NPU |
| AV | 10.48 ms | NPU |
| 注意力输出投影 | 2.17 ms | NPU |
| LayerNorm | 2.37 ms | NPU |
| FFN，含融合的 ReLU | 11.29 ms | NPU |
| 其他计算与输入输出 | 1.47 ms | CPU 输入输出约 0.02 ms，其余为 NPU |

布局相关算子里，仅 Concat 与 Reshape 就合计约 59.9 ms。对这份导出图，先改 K/V 布局和图内拼接比先改 Softmax 或 LayerNorm 更有依据。逐算子统计是运行库报告的节点时间，算子分类来自编译后的名称。它适合定位当前图的热点，硬件带宽与各算子融合后的成本还可单独测量。 [分组与计时](../../benchmarks/s1-deep.json)

## B. Zero-copy 和历史 K/V 的持久化

使用 `rknn_create_mem` 和 `rknn_set_io_mem` 将原生 FP16 缓冲区绑定一次。缓存采用运行时查询得到的 `NC1HWC2` 布局，输入在首次运行前做重排和同步。展开后的两块原生缓存共 **21 MiB**。推进历史时，CPU 只将上一步返回的 K/V 写到下一个位置，更新 mask，并同步对应缓冲区。没有每轮调用 `rknn_inputs_set`。 [板端实现](../../tools/v5turbo_s1_zero_copy.c) · [Rockchip 缓冲区接口](https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)

| 448 容量，真实 403 有效位置起步 | 单步 P50 |
|---|---:|
| 普通 FP32 I/O，固定输入 | 288.75 ms |
| 持久绑定 FP16 I/O，固定输入 | 114.69 ms |
| 持久绑定并追加一行缓存 | 115.35 ms |
| 追加一行及同步的单独计时 | 0.57 ms |

固定输入时，隐藏向量及新增 K/V 与普通 I/O 逐元素一致。再固定每步 embedding，连续追加 11 个位置，末步三路输出与逐步用普通 I/O 提交的结果也逐元素一致。这个实验验证了 DMA 缓冲区常驻和 CPU 增量写入的可行性。图内仍读取整块固定容量的 K/V，后续要测的是原生缓存布局直连注意力及避免层间全长 Concat。真实长度下，当前 115 ms 仍高于先前实测的 ARM CPU 88–90 ms/token。 [固定输入与推进校验](../../benchmarks/s1-deep.json)

## C. RKLLM 数学兼容性与 seed 875 的分歧

### 真实自定义转换与设备验证

将原 S1 权重封装成 Hugging Face 自定义模型，保留 post-LayerNorm、带偏置的融合 QKV、ReLU FFN 和外部位置 embedding。用 403 位置的真实混合 mask 对照原版。CPU FP32 的 prefill 隐藏向量通过张量断言，prefill 和随后 10 个固定输入的 logits 最大绝对差均为 **0**。RKLLM Toolkit 2.0.0 的 custom mapping **加载、FP16 构建与导出均返回 0**。 [HF 适配代码](../../tools/v5turbo_s1_rkllm_model.py)

板端上电测试发现，这版 RKLLM 探测的 DRM 节点与该板 NPU 的实际节点不同。通过单进程的设备路径别名，将 RKLLM 的探测指向已能正常跑 RKNN 的 NPU 节点后，运行库识别了 RK3588 和驱动 0.9.8，并进入模型加载。原结构随后因缺少 `output_norm.weight` 被拒绝。给诊断模型额外加一个 output norm 后，下一处缺失为 `blk.0.ffn_norm.weight`。因此这条 custom mapping 在 **RKLLM 2.0.0** 上未达到原模型的数学等价门槛，板端还没有得到该模型的真实 RKLLM hidden 或 logits。额外归一化仅用于确认运行库的结构要求。 ·  · [RKLLM Linux API](https://raw.githubusercontent.com/airockchip/rknn-llm/release-v2.0.0/rkllm-runtime/Linux/librkllm_api/include/rkllm.h)

混合 mask 也有独立的数值证据。仅把原 S1 的 prefill mask 改成全因果，保持权重和 embedding 相同，最后隐藏向量相对 RMSE 达 **20.47%**，首个 logits 最大绝对差 **5.06**，同一次随机抽样从 token 602 变为 280。这个 CPU 对照给出了后续 RKLLM 适配的验收条件。

### 固定前缀重现第 3 个 token

在板端用 CPU 和 RKNN 比较 prefill 与后续 10 次教师强制 decode。每次都喂入 CPU 原序列的前一个 token。记录原始 logits、Top‑K 边界、Top‑P 和 Top‑K 后的概率，以及按 seed 生成的完整指数随机向量。此次 `top_p=1.0`，Top‑P 保留全部未屏蔽候选。采样按原 S1 的 `argmax(p/q)` 进行，其中 `q` 是共享的指数随机数。 [原版采样函数](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/utils.py#L140) · [教师强制实现](../../tools/v5turbo_s1_teacher.py)

第 3 个 token 的前缀在两端都固定为 `[602, 140]`。CPU 和全 RKNN 路径的 Top‑K 候选集合相同，原始 top‑1 都是 492。logits 最大绝对差约 **0.0189**。两个参与竞争的候选使用相同的 `q`，在极近的分数下交换顺序。

| token | 共享指数随机数 | CPU 概率 | RKNN 概率 | CPU 的 p/q | RKNN 的 p/q |
|---:|---:|---:|---:|---:|---:|
| 114 | 0.561189 | 0.107119 | 0.107361 | **0.190879** | 0.191310 |
| 699 | 0.348788 | 0.066442 | 0.066732 | 0.190493 | **0.191326** |

在这 11 个固定前缀位置上，只有 prefill 和 decode 都用 RKNN 的路径出现了第 3 个 token 的采样分歧。只迁其中一段时，选出来的 token 均与 CPU 一致。这次分歧可由相同采样规则在不同 FP16 logits 上重现，后续自由生成会把不同的 token 带入下一轮。

## 接下来优先改的接口

当前可保留已验证的 RKNN prefill 加 ARM decode。Decode 下一版优先把历史 K/V 以注意力消费的布局存放，避免每步跨层大转置、切分和全长度拼接。用原生缓冲区复用和按有效长度读历史的实现分别对照，目标是在真实 403 位置以上将单步降到 CPU 的 88–90 ms 以下，并通过固定前缀逐步校验。RKLLM 路线的下一道门槛是验证支持 S1 post-norm 和混合 mask 的执行器接口。精度仍维持 FP16 基线。
