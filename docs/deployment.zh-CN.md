# 在 RK3588S 上运行 V5 Turbo

[首页](../README.zh-CN.md) · [实验地图](experiments.zh-CN.md) · [基准口径](../benchmarks/README.zh-CN.md) · [English](deployment.md)

建议先跑流式版。它使用通用 S1 和完整 22 层 DiT，只需准备上游模型及一条有授权的参考录音。快速版另需两个学生模型。流式 WebUI 和 API 默认使用英语，请预装[英语前端依赖与 NLTK 词典](languages.zh-CN.md)。下文以日语参考为例，日语复测脚本会显式指定日语。其他语言请按[多语言指南](languages.zh-CN.md)安装对应前端并设置参考语言。所有示例从仓库根目录执行。板端运行期间无需访问云端。

## 1　按任务准备环境

| 环境 | 实验使用的组件 | 用途 |
|---|---|---|
| x86 Linux 导出 | Python 3.12、PyTorch 2.10.0+cu126、ONNX 1.17.0、ONNX Runtime 1.21.1 | 加载上游权重，导出定长图，准备 FP32 对照 |
| x86 Linux 编译 | RKNN-Toolkit2 2.5.0 和 2.3.2 各一套、protobuf 4.25.4 | 将 ONNX 编译为 RK3588 FP16 图 |
| RK3588S 8 GB | AArch64 Linux、Python 3.14.4、PyTorch 2.10.0+cpu、RKNN Runtime 2.5.0、驱动 0.9.8 | 日语前端、ARM 计算、NPU 调用、本地服务 |

这些版本用于记录实验环境。各平台的 PyTorch 和 RKNN wheel 需匹配操作系统、Python ABI 和架构。导出端与板端分别安装适用的 PyTorch、上游推理依赖及日语前端。板端还用到了 transformers 5.3.0、x-transformers 2.35.14、numpy 2.5.5、scipy 1.18.1、librosa 1.1.0、torchmetrics 1.9.0 和 pyopenjtalk-plus 0.4.1.post11。离线前先准备好日语词典。编译器和 C 运行库请从 [Rockchip SDK](https://github.com/airockchip/rknn-toolkit2) 获取。

在导出端和板端各执行一次下列源码准备步骤。已有相同版本的上游目录时可直接链接。代码用到上游的 `module`、`AR` 和 `text`，本项目的 `tools/` 应优先出现在搜索路径中。

```bash
mkdir -p vendor runtime/weights build
git clone https://github.com/RVC-Boss/GPT-SoVITS.git vendor/GPT-SoVITS
git -C vendor/GPT-SoVITS checkout --detach 6d51ffceafbf240145619af4c92408a6e54b7924
ln -s vendor/GPT-SoVITS/GPT_SoVITS GPT_SoVITS
export PYTHONPATH="$PWD:$PWD/tools:$PWD/GPT_SoVITS:$PWD/vendor/GPT-SoVITS"
python -c 'from tools.v5turbo_reference import phonemes; print(phonemes("おはようございます。").shape)'
```

从[上游权重目录](https://huggingface.co/lj1995/GPT-SoVITS/tree/main)及 [V5 目录](https://huggingface.co/lj1995/GPT-SoVITS/tree/main/gsv-v5-pretrained)准备下列文件。保留 HuBERT 目录结构。仅加载信任的 checkpoint。

```text
runtime/
├── reference.wav          # 建议 3–10 秒，单声道 PCM16，背景干净
├── reference.txt          # 与录音逐字匹配的原文，UTF-8
└── weights/
    ├── s1v3.ckpt
    ├── s2Gv5turbo.pth
    ├── vocoder.pth
    └── chinese-hubert-base/
```

## 2　PC 导出与编译

导出时设好上述 PYTHONPATH。编译时分开指定两套虚拟环境的 Python，路径按本机调整。确保有足够空间容纳大图和临时文件，DiT 的 ONNX 单文件约 1.32 GB。

```bash
bash scripts/export-stream.sh runtime/weights build
# 清除导出环境的路径，防止混用 protobuf 和编译器
unset PYTHONPATH
export RKNN_PYTHON="$HOME/venvs/rknn-2.5.0/bin/python"
export RKNN_VOCODER_PYTHON="$HOME/venvs/rknn-2.3.2/bin/python"
bash scripts/compile-stream.sh build runtime/stream
```

[导出脚本](../scripts/export-stream.sh)生成 `wavenet-2d.onnx`、`dit-256.onnx`、`vocoder-136.onnx` 和合成测试张量。[编译脚本](../scripts/compile-stream.sh)将前两个图写入 `runtime/stream/`，声码器写入 `runtime/stream/models/`。日志在 `build/*.log`。可在 PC 上用 `sha256sum -c benchmarks/graphs.sha256` 与[原实验文件](../benchmarks/graphs.sha256)核对。本次复测的 RKNN 哈希另存于 [rebuild.sha256](../benchmarks/rebuild.sha256)。若哈希不同，请继续做数值验证。

各图沿用实测设备的编译参数。同一个 136 帧 ONNX 在 Toolkit2 2.5.0 的默认优化下生成了约 78 MB 文件，原实验用 2.3.2 生成约 36 MB 文件。两者均能导出，文件大小本身无法说明音质或速度。

| 图 | Toolkit2 | optimization_level | 实测图大小（字节） |
|---|---|---:|---:|
| wavenet-2d | 2.5.0 | 0 | 60,752,576 |
| dit-256 | 2.5.0 | 3 | 679,639,939 |
| vocoder-136 | 2.3.2 | 3 | 35,695,917 |

将仓库、上游依赖、`runtime/` 和 `build/check/` 放到板上相同的相对路径。这些大文件和参考语音已由 Git 忽略，单独复制即可。无需把 ONNX 或编译器放到设备上。

## 3　板端编译和固定输入校验

准备 GCC、OpenMP 和 RKNN SDK。下面假设 `rknn_api.h`、AArch64 版 `librknnrt.so` 都在 `$HOME/rknn-sdk`。重新进入终端时也要设好 PYTHONPATH 和 LD_LIBRARY_PATH。

```bash
export RKNN_SDK="$HOME/rknn-sdk"
export LD_LIBRARY_PATH="$RKNN_SDK${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$PWD:$PWD/tools:$PWD/GPT_SoVITS:$PWD/vendor/GPT-SoVITS"
export HF_HUB_OFFLINE=1
bash scripts/build-board.sh runtime stream

gcc -O3 -I"$RKNN_SDK" -L"$RKNN_SDK" tools/v5turbo_vocoder_board.c -lrknnrt -lm -o build/verify
./build/verify runtime/stream/models/vocoder-136.rknn build/check/mel.f32 build/check/reference-pcm.f32 3
```

[实机示例](../benchmarks/vocoder-replay.json)输出 65,280 个采样点，相对 RMSE 约 1.34%。这是一个固定输入的数值检查，无法替代听评。流式版编译时指定 `V5_DIT_FRAMES=256`，快速版使用 512 帧。两个动态库和对应图必须配套。

## 4　启动本地 WebUI

```bash
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=131072 MALLOC_MMAP_THRESHOLD_=131072
taskset -c 4-7 python -u tools/v5turbo_webui.py --mode stream --reference-language ja \
  --board-root "$PWD/runtime" --state "$HOME/.local/share/gpt-sovits-rknn" \
  --bind 127.0.0.1 --port 7865
```

CPU 4–7 对应测试设备的四个 A76 大核。其他设备先确认核心编号。首次启动要加载模型、处理参考音频。等 `/healthz` 返回 `ready` 后，在板端另一个终端运行以下命令。脚本会预热一次，再测三种长度各三次，保存结果并校验 WAV。

```bash
curl -fsS http://127.0.0.1:7865/healthz
python scripts/measure-stream.py --base http://127.0.0.1:7865 --out stream-results.json
```

用浏览器访问板端本机的 `http://127.0.0.1:7865`。远程访问可从工作站执行 `ssh -N -L 7865:127.0.0.1:7865 user@board`，替换设备账号和主机名。服务无内置身份验证。保持回环监听，妥善保管状态目录中的请求文本、音频和 SQLite 数据库。更换流式参考音频后需重启服务。

可选的 [systemd 用户服务](../scripts/gpt-sovits-rknn.service)默认项目位于 `~/gpt-sovits-RKNN`，Python 在项目的 `.venv/bin/python`。先停止占用该端口的手动测试进程，检查模板路径后安装。

```bash
install -Dm644 scripts/gpt-sovits-rknn.service "$HOME/.config/systemd/user/gpt-sovits-rknn.service"
systemctl --user daemon-reload
systemctl --user enable --now gpt-sovits-rknn.service
journalctl --user -u gpt-sovits-rknn.service -f
```

## 5　扩展为整段快速版

先按[独立分句实验](lab/s1-independent.md)和[声学实验](lab/acoustic-round.md)准备匹配的 D 学生与 11 层两步 DiT。这里展示已有 checkpoint 后的步骤。训练所需的教师输出、语料和学生权重均需自行准备。

```bash
python tools/v5turbo_s1_student_rknn.py --checkpoint runtime/s1-independent/checkpoints/d.pt --frames 128 --output build/d.onnx
python tools/v5turbo_dit_distill.py export --weights runtime/weights --checkpoint build/half-two.pt --output build/dit-half-two.onnx
python tools/v5turbo_vocoder.py export --frames 408 --weights-dir runtime/weights --output build/vocoder-408.onnx
```

用 [compile-stream.sh](../scripts/compile-stream.sh) 中的 `python tools/v5turbo_vocoder.py compile --onnx INPUT --output OUTPUT --log LOG` 分别编译上面三个图。D 与 DiT 使用 2.5.0，408 帧声码器使用 2.3.2。WaveNet 和 136 帧声码器可使用流式版对应文件。将结果按 [board_pipeline](../tools/v5turbo_webui.py) 的约定放置。

```text
runtime/s1-independent/
├── checkpoints/d.pt
├── rknn/d.rknn
├── reference/
│   ├── ri05/{Ri05_06_010.wav,Ri05.txt}
│   └── jsut/{reference.wav,reference.txt}
└── variants/
    ├── dit-half-two.rknn
    ├── wavenet-2d.rknn
    └── models/{vocoder-136.rknn,vocoder-408.rknn}
```

板端执行 `bash scripts/build-board.sh runtime fast`，启动命令中改成 `--mode fast` 并指定独立的状态目录。快速版先合成整段再提供 WAV，上传新参考还需要 FFmpeg。两个模式如需同时运行，请使用不同端口，并预留额外内存。

## 排查顺序

- 遇到 `FieldDescriptor ... label` 时，先检查 RKNN 编译环境的 protobuf。此次复测使用 7.37 时出错，改用 4.25.4 后通过该步骤。
- 无法找到 `module`、`AR` 或 `text` 时，检查源码版本、符号链接、PYTHONPATH 和启动目录。
- 内存紧张时先关闭多余实例。RKNN 路径构建 CPU 条件编码器时跳过已交给 NPU 的 DiT 层，避免长期保留一份完整 CPU 副本。
- 遇到异常声音时先做固定 Mel 重放，再核对参考文本、图的帧长和动态库。最后才调整窗口与采样步数。[声码器排查记录](lab/vocoder-quality.md)给出了编译通过但数值异常的例子。
