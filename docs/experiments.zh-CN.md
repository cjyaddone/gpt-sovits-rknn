# 实验地图

[项目首页](../README.zh-CN.md) · [复算结果](../benchmarks/README.zh-CN.md) · [部署指南](deployment.zh-CN.md) · [English](experiments.md)

各轮记录保留当时的输入、硬件、指标与决策。早期分析中的目标和估算只代表当时的假设。优先查看配对实验和实测数据。可执行代码位于 [tools](../tools/)，原始语音、逐句训练标签、模型和中间张量留在实验环境。

## 01　从 CUDA 基线到完整板端链路

| 记录 | 核心问题 | 实现 |
|---|---|---|
| [迁移设计与最早的实板对照](lab/plan.md) | 如何用固定输入定位导出、编译和运行时误差。包含单块、分段图及整图实验，后续量化和线性注意力属于研究设想 | [基线](../tools/v5turbo_baseline.py) · [Vocoder](../tools/v5turbo_vocoder.py) · [C 重放](../tools/v5turbo_vocoder_board.c) |
| [端到端耗时分解](lab/inference-analysis.md) | 交换两端的 Mel 后，波形误差跟着哪个阶段变化。哪些条件能随参考音频缓存 | [参考编码](../tools/v5turbo_reference.py) · [CUDA 数据](../benchmarks/baseline.json) |
| [原版 S1 整链](lab/integrated-s1-results.md) | 对比 CPU 和全图 NPU 生成，分离一次性交接、逐 token 解码和首个 PCM | [整链](../tools/v5turbo_integrated.py) · [对照评分](../tools/v5turbo_integrated_quality.py) |
| [DiT 桶长与步数](lab/dit-buckets.md) | 512 / 384 / 256 帧与四步 / 两步交叉组合。固定 128 帧目标，512×4 到 256×2 的声学总耗时从 3.167 降到 0.809 秒，参考尾窗也随之缩短 | [导出](../tools/v5turbo_dit.py) · [桶长实验](../tools/v5turbo_dit_buckets.py) · [Euler 循环](../tools/v5turbo_dit_board.c) |

## 02　自回归 S1 与内存布局

| 记录 | 做法与结论 | 实现 |
|---|---|---|
| [Prefill 与 Decode 拆分](lab/s1-rkllm.md) | 同一份参考测试 CPU、混合推理和整图 RKNN。频繁搬运 K/V 足以抵消矩阵运算收益 | [S1 导出](../tools/v5turbo_s1.py) · [板端探针](../tools/v5turbo_s1_board.c) |
| [图容量、持久缓冲与固定前缀](lab/s1-decode-experiments.md) | 将有效历史固定为 64，增大编译容量仍然变慢。原生 FP16 缓冲使另一组 403 位置样本从 288.8 降至 114.7 ms/token | [原生 I/O](../tools/v5turbo_s1_zero_copy.c) · [Teacher](../tools/v5turbo_s1_teacher.py) |
| [K/V 布局消融](lab/s1-cache-layout-results.md) | 单独测量按头布局和移除拼接的收益，核对 logits、K/V 和逐步采样。403 容量的图也可能慢于对齐的 416 档 | [逐步追踪](../tools/v5turbo_s1_layout_trace.py) · [原始计时](../benchmarks/s1-layout.json) |

**RKLLM 兼容性实验。** 2.0.0 自定义转换器可以生成文件，运行库要求原 S1 缺失的归一化参数。把原始混合掩码改成全因果掩码还会使最后隐藏状态相对 RMSE 达到 20.47%。因此没有把 RKLLM 作为可部署后端。[模型映射](../tools/v5turbo_s1_rkllm_model.py) · [转换](../tools/v5turbo_s1_rkllm.py) · [设备验证](../tools/v5turbo_s1_rkllm_board.cpp)

## 03　语义蒸馏与长句漏读

| 记录 | 研究变量 | 实现 |
|---|---|---|
| [One-pass / Masked 学生](lab/s1-students.md) | 共享伪时长标签，比较单次预测与 1 / 2 / 4 / 8 轮掩码解码。四轮作为折中配置 | [语料](../tools/v5turbo_s1_student_data.py) · [网络](../tools/v5turbo_s1_student.py) · [训练评测](../tools/v5turbo_s1_student_run.py) |
| [时长与软对齐消融](lab/s1-ablation.md) | 对换教师与学生时长、固定总长度、Cross-Attention 和录音标签 | [真实语义码](../tools/v5turbo_s1_student_real.py) · [导出](../tools/v5turbo_s1_student_rknn.py) · [设备端](../tools/v5turbo_s1_student_board.c) |
| [长句生成排查](lab/s1-long-quality.md) | 分句、语速、停顿和句末错误如何影响 ASR | [长句合成](../tools/v5turbo_s1_long.py) · [质量对照](../tools/v5turbo_s1_long_quality.py) |
| [固定语义码审计](lab/long-audit.md) | 逐块核对目标帧、参考帧和重叠区域，复用相同语义码隔离 S2 与声码器 | [S2 剖析](../tools/v5turbo_s2_profile.py) |
| [时长实验 A–D](lab/s1-duration-ablation.md) | A 重建分句，B 加累计边界损失，C 加时长扰动和重采样，D 同时使用两种机制 | [实验驱动](../tools/v5turbo_s1_duration_experiment.py) |
| [独立验证](lab/s1-independent.md) | 23 原句 × 2 参考 × 3 seed。另在板端子集验证 C 和 D，C 总 PER 更低，D 的删除更少 | [分组、对齐与汇总](../tools/v5turbo_s1_independent.py) |

## 04　声学图与质量验证

- [声学优化与长句回归](lab/acoustic-round.md)覆盖 11 层两步、22 层一步、一步时间调制常量折叠、WaveNet 与混合窗口。一步图折叠后体积从 656 降至 386 MiB，仅用两个请求做验证。[DiT 蒸馏](../tools/v5turbo_dit_distill.py) · [S2 WaveNet](../tools/v5turbo_wavenet.py) · [配对计时](../tools/v5turbo_acoustic_bench.py)
- [15 组盲听](lab/blind-review.md)分别比较 S1、DiT 与原录音。板端 D 在 4 组对比中均获偏好，11 层两步与原始两步的 4 组 GPU 对比均被评为相同。只有一份评分，不能据此推断普遍偏好。
- [金属音与声码器诊断](lab/vocoder-quality.md)固定 Mel 复放，比较谱收敛、F0、接缝和真实录音重建。额外的 128 / 140 / 200 / 452 / 460 帧图改善部分长度，长句候选 RTF 为 0.400，默认快速版继续使用 136 / 408 两档。[重放](../tools/v5turbo_vocoder_quality.py) · [子图](../tools/v5turbo_vocoder_subgraphs.py) · [探针](../tools/v5turbo_vocoder_probe.c) · [评分](../tools/v5turbo_vocoder_metrics.py)

### 10 秒配对复测

[五个配置的原始时间](../benchmarks/ten/)来自同一批自然产生 250 个语义码的输入。组合优化将合成耗时从 7.31 降到 4.41 秒。[复测步骤和指标](../benchmarks/README.zh-CN.md)与原长句听评各自独立。

## 05　面向首段延迟的流式实现

1. 原版 S1 进行 FP32 提示编码。[ARM 内核](../tools/v5turbo_ar_arm.c)按输出行量化权重，用 NEON 点积计算线性层，注意力和归一化保留浮点。[Python 封装](../tools/v5turbo_ar_arm.py)预分配 K/V 空间，原位追加。
2. [分段调度](../tools/v5turbo_stream.py)首段取 44 码，后续取 50 码。S2 最多回看 12 码、前瞻 4 码。每码对应 4 帧 Mel，每帧 10 ms。使用 256 帧完整 22 层图，最近 32 帧可作为滚动参考。
3. S1 生成后续语义码时，DiT 执行 Euler 更新。首段特征准备超过 1.15 秒时取两步，否则取三步。后续按播放余量选择两至四步。只有余量达到 2.2 秒且已用时间不超过已处理音频时长的 80% 时才采用四步。
4. DiT 和声码器分别申请 RKNN 掩码 7，允许调度到三个核心。独立线程按顺序发出 PCM，保留 12 帧尾部，收到下一段后重算接缝。主线程最多保留一个待完成的声码器任务。
5. [WebUI](../tools/v5turbo_webui.py)把 PCM 推给浏览器并保存 WAV。[播放器](../tools/v5turbo_webui_static/app.js)用 Web Audio 安排片段，初始缓冲 50 ms。[实板测试](../scripts/measure-stream.py)核对 HTTP 首段时间、供音余量和 WAV 一致性。


## 06　多语言文本处理

[通用前端](../tools/v5turbo_languages.py)处理目标与参考语言，按音素对齐普通话 BERT 特征。流式分组同步切分、拼接两类张量。这一流程保留原预训练 S1，各种语言共用板端声学图。[配置与验证](languages.zh-CN.md) · [前端测试](../scripts/check-languages.py)
