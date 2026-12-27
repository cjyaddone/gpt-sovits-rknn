# GPT-SoVITS V5 Turbo 迁移到 RK3588 的学习计划

[实验索引](../experiments.md) · [本轮数据](../../benchmarks/baseline.json) · [项目首页](../../README.md)

目标是在 RK3588 上本地运行 V5 Turbo 参考声线 TTS，逐步把有收益的计算迁到 NPU。第一轮以 Linux aarch64、单请求、正常语速、预设参考、离线整段输出为起点。沿用 V5 Turbo 原始权重、4 步 Euler 和 `CFG=0`。先验证迁移前后的行为，再分别试量化和结构改造。代码阅读基于当前工作区的 `6d51ffc`。 [Turbo 采样参数](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py#L50) · [RK3588 规格](https://www.rock-chips.com/a/en/products/RK35_Series/2022/0926/1660.html)

```mermaid
flowchart LR
    A[说话人参考录音与逐字稿] --> B[参考特征与语义 token 缓存]
    C[目标台词] --> D[文本前端与 S1 GPT]
    B --> D
    D --> E[S2 生成目标声学条件]
    B --> E
    E --> F[CPU 分块与 Euler 更新]
    F -->|当前 Mel 和条件| G[NPU 单步 DiT]
    G -->|速度场| F
    F --> H[NPU V5 声码器]
    H --> I[48 kHz PCM]
```

第一版让 ARM CPU 负责前端、S1、S2 条件编码和采样调度。先用声码器验证 RKNN 工具链，再把单步 DiT 迁过去。完整流程跑通后，按板端耗时决定是否继续迁目标声学编码、BERT 和 GPT。预设角色的 CNHuBERT、量化器和参考声学编码可以提前运行。 [参考条件与合成入口](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L1783)

## 1. 建立可重放的 3090 基线

- 用 Python 小脚本直接加载 `s2Gv5turbo.pth` 和 V5 `vocoder.pth`。工作区已有这两份权重。跑完整文本链还需要 `s1v3.ckpt`、中文 BERT 和 CNHuBERT。权重齐全前，可以用合成张量验证声学图和导出接口，并把这些测试标记为数值测试。 [默认权重路径](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/config.py#L13) · [声码器加载](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L726)
- 先做一组**真实有效总长 512 帧**的固定输入，例如 312 帧参考加 200 帧目标。再保留短句、接近 1000 帧的长块和一个跨块样例。在真实语料可用后，同时收集一条正常样本和一条已知吞词样本。
- 保存目标和参考语义 token、目标音素、参考 Mel、参考与目标声学条件，以及已经乘过 `0.875` 的初始噪声张量。逐步保存 DiT 的四组输入和速度输出 `v`，最后保存目标 Mel 和声码器的浮点输出。用同一份噪声张量重放，避开不同运行时随机数实现的差异。

**阶段产物**是固定输入、参考输出和一个可重复计时脚本。先学会按 `v → 四步 Mel → 波形` 找到误差最早出现的位置。 [CFM 采样循环](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1121)

### 运行基线脚本

在已安装仓库 PyTorch 依赖的环境里，从仓库根目录运行。首次默认在 `output/v5turbo-baseline/` 生成四组样本和 `report.json`。再次采集时指定新的输出目录。

```bash
python tools/v5turbo_baseline.py
python tools/v5turbo_baseline.py --replay output/v5turbo-baseline/fixed512.npz
python tools/v5turbo_baseline.py --case fixed512 --precision fp32 --output-dir output/v5turbo-fp32
```

脚本用 forward hook 在原版 DiT 的每次调用后保存张量，单独执行不带 hook 的预热和计时，避免把 GPU 到 CPU 的保存开销算进推理。每个 `.npz` 内，`chunk_0_step_0_x` 是进入第一步的初始状态，已经过温度缩放和参考前缀清零。`chunk_0_prompt_x`、`chunk_0_mu`、`chunk_0_lengths` 在同一块内复用。`--replay` 使用每块记录下来的提示和初始状态，逐步核对 `x`、`v`、最终 Mel 和浮点采样。跨块的原始上下文来自正式 V5 分块实现，重放则固定每块的记录上下文来隔离误差。合成张量样本用于数值和性能验证，真实语料另用于听辨和 INT8 校准。 [基线脚本](../../tools/v5turbo_baseline.py)

## 2. 先用声码器验证导出和上板

沿用仓库的 `Generator` 参数及已移除 weight norm 的加载流程。首个图用固定 `[1, 100, 200]` 的反归一化 Mel，输出 `[1, 1, 96000]` 浮点采样。先对比 PyTorch 与浮点 ONNX，再用 `RKNN-Toolkit2` 以 `target_platform="rk3588"` 构建浮点 `.rknn`，在板端用 Toolkit-Lite2 调用。记录转换器、`librknnrt` 和驱动版本。 [V5 声码器结构](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L735) · [Rockchip 模型转换与运行时](https://github.com/airockchip/rknn-toolkit2)

如果 `ConvTranspose1d` 的 3D 排布无法编译或落到 CPU，先拿一层做最小实验，试加一个大小为 1 的空间维，改写成等价的 `ConvTranspose2d`。逐层核对权重布局、stride、padding 和输出长度，再替换到完整图。后续可变长度声码器若采用分窗，需要保留卷积所需的左右上下文再裁剪，验收时听接缝。 [Generator 上采样和残差块](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L455)

**阶段产物**是可在板端重放的声码器模型。检查输出有限、长度等于 `480 × T`，并与浮点基线对比边缘波形和频谱。

### 200 帧声码器导出与重放

先在有 PyTorch、ONNX 和 ONNX Runtime 的环境导出。再换到装有 RKNN-Toolkit2 的编译环境执行 `compile`。传入 `--fixture` 会在 PC 上额外跑一次模拟器对照。

```bash
python tools/v5turbo_vocoder.py export \
  --fixture output/v5turbo-fp32/fixed512.npz \
  --output output/v5turbo-vocoder/vocoder-200.onnx

python tools/v5turbo_vocoder.py compile \
  --onnx output/v5turbo-vocoder/vocoder-200.onnx \
  --fixture output/v5turbo-fp32/fixed512.npz \
  --output output/v5turbo-vocoder/vocoder-200.rknn \
  --log output/v5turbo-vocoder/rknn-2.3.2.log
```

在本机，ONNX Runtime 和 PyTorch CPU 的波形最大绝对误差为 `1.08e-6`。Toolkit2 `2.3.2` 自动把其中五个一维转置卷积降到内部 4D 布局，原始 3D 输入可以直接编译。FP16 模拟器与 3090 FP32 样本的最大误差为 `2.46e-3`，RMSE 为 `1.07e-4`，输出形状是 `[1, 1, 96000]`。这些数字用于同一组合成样本的数值对照。 [声码器转换脚本](../../tools/v5turbo_vocoder.py)

实板验证时，把 `v5turbo_vocoder.py`、`vocoder-200.rknn` 和 `fixed512.npz` 放到 RK3588 的同一个目录。板端命令只用 NumPy 和 RKNN-Toolkit-Lite2，报告包含与 FP32 基线的误差和实际 API 延迟。 [RKNN Lite2 板端接口示例](https://github.com/airockchip/rknn-toolkit2/blob/master/rknn-toolkit-lite2/examples/resnet18/test.py)

```bash
python v5turbo_vocoder.py board \
  --rknn vocoder-200.rknn --fixture fixed512.npz \
  --report vocoder-board.json
```

板上系统 Python 超出 Lite2 wheel 的支持范围时，可以直接走 C API。先在 PC 用 `raw-fixture` 把 `.npz` 解为连续的 FP32 张量，然后把模型、两个张量文件、C 源码以及同版本的 Rockchip ARM64 `rknn_api.h` 和 `librknnrt.so` 放进板上的同一个目录。运行库可以留在该目录，通过 `LD_LIBRARY_PATH=.` 加载。 [RKNN Lite2 Python 版本](https://pypi.org/project/rknn-toolkit-lite2/) · [RKNN 2.3.2 C API](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_api.h)

```bash
# PC
python tools/v5turbo_vocoder.py raw-fixture \
  --fixture output/v5turbo-fp32/fixed512.npz \
  --output-dir output/v5turbo-vocoder/board

# RK3588
gcc -std=c11 -O2 -Wall -Wextra -Werror -I. v5turbo_vocoder_board.c \
  -L. -lrknnrt -lm -o vocoder-board
LD_LIBRARY_PATH=. ./vocoder-board vocoder-200.rknn mel.f32 reference-pcm.f32 50
```

C 程序从模型查询输入输出形状，以 `rknn_inputs_set → rknn_run → rknn_outputs_get` 执行，预热时对齐 FP32 波形，随后记录输入提交到输出可读取的延迟，并单独保存 RKNN runtime 报告的运行时间。 [板端 C 校验程序](../../tools/v5turbo_vocoder_board.c)

需要查看算子落点时，用相同指令把重复次数改为 `1` 并加上 `--profile`，标准错误会输出逐层报告。正式计时使用默认模式，避免逐层采集开销进入延迟。 [RKNN 性能统计示例](https://github.com/airockchip/rknn-toolkit2/blob/master/rknn-toolkit2/examples/functions/npu_device_test/README.md)

LubanCat 4 实测使用 `librknnrt 2.3.2` 与驱动 `0.9.8`。200 帧固定输入输出 96,000 个采样点，50 次实板测量的 P50 为 **244.4 ms**，P95 为 **272.2 ms**，仅声码器 RTF 为 **0.122**。相对 3090 FP32 参考，最大绝对误差为 `2.30e-3`，RMSE 为 `1.20e-4`。这组误差来自合成样本，后续还需要真实 Mel 对照。逐层报告显示，编译后的 169 行中 165 行在 NPU，CPU 上有两处 `exConvTransposePad` 和输入、输出各一处。两处 padding 在独立的逐层采集里合计约 21.5 ms。结果位于 `output/v5turbo-vocoder/board/`。

## 3. 导出单步 DiT，CPU 实现四步采样

### 单步接口

先用原始注意力、固定 `batch=1` 和 `T=512`，保留真实的模型结构。封装 `vits_model.cfm.estimator`，把 `DiT.forward()` 的 `[1, T, 100]` 输出转置回 CFM 所需的布局。V5 Turbo 无 `dt` embedding、默认单条件支路，适合先做单步图。以 ONNX opset 17 为起点，对照导出后的实际算子列表和转换日志。 [DiT 前向接口](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/backbones/dit.py#L157) · [V5 CFM 设置](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py#L16)

| 张量 | 形状 | 用途 |
|---|---|---|
| `x` | `[1, 100, T]` | 当前采样状态，参考段在状态中清零 |
| `prompt_x` | `[1, 100, T]` | 参考 Mel 放在前缀，目标区域填零 |
| `mu` | `[1, 512, T]` | 参考和目标拼接后的声学条件，按 DiT 接口排列 |
| `lengths`、`t` | 各 `[1]` | 有效长度和当前采样时间 |
| `v` | `[1, 100, T]` | 预测的 Mel 速度场 |

```python
# 示意。dit_step 的输出已经转置为 [1, 100, T]。
x = initial_noise.copy()
x[..., :reference_frames] = 0
for t in (0.0, 0.25, 0.5, 0.75):
    v = dit_step(x, prompt_x, mu, lengths, t)
    x = x + 0.25 * v
    x[..., :reference_frames] = 0
target_mel = x[..., reference_frames:valid_frames]
```

只维护一份 DiT 权重并复用同一个 RKNN context。先对齐 PyTorch 与 ONNX 的单步输出，再对齐板端 FP16 的单步和四步结果。固定 512 帧全部有效时，可以单独测试省略全有效 mask。将来存在 padding 时需要保留有效长度的语义。 [CFM 的 Euler 更新](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1191) · [SDPA 和 mask](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/modules.py#L265)

### 把性能问题拆小

- **算子回退。** 先检查 SDPA、RoPE、`Transpose`、归一化、分组卷积的编译和板端执行情况。需要拆 SDPA 时，先试等价的 `MatMul → mask → Softmax → MatMul`。如果注意力分数被完整物化，16 个头、1000 帧的一份 FP16 分数矩阵约 31 MiB，板端需量实际带宽与耗时。 [DiT 注意力实现](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/modules.py#L256) · [RKNN 性能查询](https://github.com/airockchip/rknn_model_zoo/blob/main/3rdparty/rknpu2/include/rknn_api.h)
- **重复条件计算。** 第一轮可以把条件处理放在一步图里，方便验证。对齐后，沿用现有 `prepare_static_cache()` 的拆分，把条件投影、mask 和 RoPE 提到循环外，再测真实收益。先按有效长度算条件，分桶时再对照卷积和 GRN 的边界行为。 [静态条件缓存](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/backbones/dit.py#L135) · [GRN](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/modules.py#L99)
- **动态长度。** 固定档通过后，再试较短与较长的档位，例如 512、768 和 1000 总帧。按原实现保留最多 500 帧参考，目标块最多 `min(640, 1000 - R)` 帧，后续块用上一块最多 32 帧尾部更新参考提示。长度档位只是编译形状，逻辑长度及切块规则仍按 V5。 [V5 滚动分块](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models_v5.py#L50) · [RKNN 动态形状示例](https://github.com/airockchip/rknn-toolkit2/blob/master/rknn-toolkit2/examples/functions/dynamic_shape/README.md)

**阶段产物**是 RK3588 上可重放的「四步 DiT → V5 声码器」。从固定输入开始，随后验证变长和跨块。

### 512 帧单步图与分段编译

这版的 ONNX 接收当前 `x`、每块只算一次的条件投影，以及四步各自的时间嵌入。RoPE 固定为该档的 512 个位置，注意力仍是原版双向 Softmax。因为这个样本的 512 帧都有效，可以省略全有效 mask。ONNX Runtime 四步重放后的目标 Mel 与 3090 FP32 基线的最大差值为 `1.73e-6`。 [单步导出和重放脚本](../../tools/v5turbo_dit.py)

RKNN-Toolkit2 2.3.2 编译完整图和单个 block 都在 `rknn building` 阶段崩溃。2.5.0 的单个 block 通过实板验证，输出相对 RMSE 约 `0.21%`。随后用 2.5.0 把 22 层编译为 `4+4+4+4+4+2` 六段。第一段负责输入投影和位置卷积，中间段传递隐藏状态，最后一段输出速度场。**Euler 仍是四步，每步顺序调用六段。** 尝试提前计算 AdaLN 参数的浮点版本也通过了 ONNX 对照，但 2.3.2 的完整图编译依然崩溃。 [板端 DiT 程序](../../tools/v5turbo_dit_board.c) · [固定条件与 DiT block](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/backbones/dit.py#L221)

```bash
python tools/v5turbo_dit.py export --blocks-per-part 4 \
  --fixture output/v5turbo-fp32/fixed512.npz \
  --output output/v5turbo-dit/split/dit-512.onnx

# 在 RKNN-Toolkit2 2.5.0 环境执行
for graph in output/v5turbo-dit/split/dit-512-part-*.onnx; do
  python tools/v5turbo_dit.py compile --onnx "$graph" --output "${graph%.onnx}.rknn"
done
python tools/v5turbo_dit.py raw-fixture \
  --inputs output/v5turbo-dit/split/dit-512.inputs.npz \
  --output-dir output/v5turbo-dit/board
```

将六个 `.rknn` 放进板端 `split/`，把 `board/` 的 `.f32` 张量放进 `fixture/`。使用 ARM64 `librknnrt.so` 2.5.0 编译运行程序。每次重放都从同一份初始 `x` 出发，CPU 在每步结束后只更新目标区，再把所得的 200 帧目标 Mel 保存下来。

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -I. v5turbo_dit_board.c \
  -L. -lrknnrt -lm -o dit-board
LD_LIBRARY_PATH=. ./dit-board --split split 6 fixture 312 3 sampled-mel.f32
```

RKNN-Toolkit2 2.5.0 也完成了完整图编译。实际部署这组固定长度样本时优先用完整图，让每步只调用一次 RKNN。分段版是可对照的回退路径。

```bash
# PC，使用与分段版相同的浮点导出和 RKNN 2.5.0 环境
python tools/v5turbo_dit.py export --fixture output/v5turbo-fp32/fixed512.npz \
  --output output/v5turbo-dit/dit-512.onnx
python tools/v5turbo_dit.py compile --onnx output/v5turbo-dit/dit-512.onnx \
  --output output/v5turbo-dit/dit-512-2.5.0.rknn

# RK3588，复用同一组 fixture
LD_LIBRARY_PATH=. ./dit-board dit-512-2.5.0.rknn fixture 312 3 sampled-mel-full.f32
```

在 LubanCat 4 上，六段版和完整版四步中位耗时分别为 **3.414 s** 和 **2.988 s**，各测三次，两者最终 Mel 逐元素一致。完整图单步中位耗时 **747 ms**。同输入下，目标 Mel 相对 FP32 的相对 RMSE，3090 FP16 约 **0.81%**，RK3588 FP16 约 **6.13%**。板上声码器接收该 Mel 后仍得到 96,000 个有限波形采样点。将四步采样和声码器的中位耗时相加，2 秒目标语音约需 **3.23 s**，声学 RTF 约 **1.62**，未计入 S1 和条件预处理。

当前结果表明原版 Softmax DiT 已能在这张板上执行。INT8 的质量对照应同时保留板端 FP16 和 3090 FP32 两条基线，先查清端侧 FP16 的额外误差。实板报告位于 `output/v5turbo-dit/board/`，样本仍是固定 512 帧的合成条件。

## 4. 做 RKNN 混合 INT8 量化

从 3090 上采集的真实合成轨迹导出 `.npy` 校准输入。多输入按 ONNX 的输入顺序配对，覆盖四个时刻、实际使用的帧长、短句和长句，以及不同参考录音。单独留一批台词和参考做验证。用同一份浮点 ONNX 建 FP16 基线与 INT8 版本，避免把导出改图的差异混进结果。 [Rockchip PTQ 转换示例](https://github.com/airockchip/rknn_model_zoo/blob/main/examples/yolo_world/README.md)

依次测量 **FP16、FFN 优先 INT8、FFN 加 QKV 和输出投影 INT8**。先保留 Softmax、归一化、输出头和 Euler 状态的浮点精度，实际能保留哪些层取决于转换器的融合与混合量化设置。记录图中各算子的实际精度和设备。若某组有退化，从第一处误差明显扩大的层回退精度，再测速度。只有混合 PTQ 难以兼顾速度和漏字率时，再研究在 3090 做 QAT，并先用小图验证 RKNN 是否识别量化参数。 [RKNN 量化与算子更新](https://github.com/airockchip/rknn-toolkit2/blob/master/CHANGELOG.md) · [Rockchip QAT 示例](https://github.com/airockchip/rknn-toolkit2/blob/master/rknn-toolkit2/examples/pytorch/resnet18_qat/README.md)

**阶段产物**是同一批固定样本上的 FP16／混合 INT8 对照。逐步 `v` 的误差用于定位，四步 Mel、人工听辨和漏字率决定这次量化是否值得保留。

## 5. 接回文本到目标语音，再迁其他模型

1. **先接完整链。** 参考录入时缓存参考音素和 BERT 特征、参考语义 token、`ge`、参考条件和参考 Mel。缓存按参考内容、文本与语言、模型版本和生成精度失效。目标端音素化、目标 S1 token 和 `decode_encp` 先由 ARM CPU 跑。对照原版确认采样、分块、输出采样率和停顿。 [参考缓存](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L849) · [目标声学编码](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1359)
2. **再迁逐句运行的编码器。** 按 profile 选 `decode_encp` 或中文 BERT。前者可先让 CPU 做码本查询、长度计算和语速选择，再验证其余子图。BERT 先导出实际使用的隐藏层，分词与 `word2ph` 展开仍留在 CPU。预设角色模式下，CNHuBERT 主要发生在录入时，可以排在后面。 [中文 BERT 特征](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TextPreprocessor.py#L191)
3. **最后测试 S1 prefill 和 decode。** 以 ARM 上的 ONNX Runtime 为基线，复用仓库已有拆分思路。逐 token 比对 logits 和 EOS，先验证 prefill，再评估 NPU decode。将 KV cache 改成固定容量并按位置更新，采样和停止判定留在 CPU。每 token 搬运完整 K/V 会抵消速度收益，优先量交接和同步。 [S1 ONNX 导出入口](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/onnx_export.py#L132) · [默认 KV 追加实现](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/AR/models/t2s_model.py#L176)

**阶段产物**是从说话人参考和目标文本到 48 kHz PCM 的板端演示，以及每个模块的运行设备、耗时和峰值内存记录。当前版本的 V5 常规入口在请求流式时会回退到分段输出，首版按离线整段验证。 [流式回退](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/TTS_infer_pack/TTS.py#L1214)

## 6. 把线性注意力作为独立实验

先看原结构混合 INT8 的板端 profile。如果注意力仍主要卡在大分数矩阵或布局转换，才做一个等形状的双向 linear attention 小图，与原注意力分别测 RKNN 延迟和峰值内存。保持参考与目标之间的双向可见性，明确有效帧 mask 和位置编码的处理。直接替换会改变预训练模型的速度场；原轨迹与学生模型必须在相同参考、时间步和噪声条件下比较。 [V5 的双向 SDPA](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/f5_tts/model/modules.py#L285) · [线性注意力原论文](https://proceedings.mlr.press/v119/katharopoulos20a.html)

小图确实更快时，再用原 Turbo 做教师，以原模型的逐步速度输出为蒸馏目标，验证四步采样质量。如果 profile 显示主要成本来自 FFN、投影或运行时拷贝，先优化这些部分。V5 在 500–1000 帧下，注意力的 `QKᵀ` 和 `AV` 大约占主要矩阵乘法算量的 11%–20%，板端耗时占比需要实测。 [DiT 宽度和层数](https://github.com/RVC-Boss/GPT-SoVITS/blob/6d51ffceafbf240145619af4c92408a6e54b7924/GPT_SoVITS/module/models.py#L1312)

## 验收和实验顺序

| 验证层级 | 记录什么 |
|---|---|
| 单步 DiT | 实际有效帧和编译帧数、每步延迟、速度输出误差、NPU／CPU 回退 |
| 四步声学链路 | 合成延迟、声学 RTF、峰值内存、目标 Mel 的长度和数值差异 |
| 文本到语音 | 首段可播放 PCM 延迟、端到端 RTF、P50/P95、漏字和重复字、音色相似度、分块接缝 |

RTF 是耗时除以输出音频时长。固定同一批台词、参考、配置和初始噪声，分别报告冷启动与常驻预热后的结果。板端性能至少记录主机观察到的耗时和 NPU 运行时间，二者之间的差值有助于定位输入输出复制、调度和后处理。音质先与原 V5 Turbo 对照，保留原模型已吞词的标签，避免把底模问题算成移植回归。若以实时为目标，再看端到端 RTF 能否持续低于 1。

第一轮按 **3090 固定输入 → 声码器上板 → 单步 DiT FP16 → 四步重放 → 混合 INT8**推进。每次只替换一个模块或一个精度配置。这个顺序允许在完整权重或板卡未就绪时，先用现有 S2 和声码器完成 PC 上的重放与浮点 ONNX 对照。
