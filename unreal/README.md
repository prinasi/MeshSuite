# Unreal Engine 部署与评估

用已有的 MeshSuite checkpoint，在 **Linux + Vulkan** 上跑 Standard UE 和 Custom UE，输出画质指标及 FPS。批跑入口覆盖 Mip-NeRF 360、Tanks and Temples 和 NeRF-Synthetic 的 2DTS、Triangle Splatting、MeshSplatting 和 DiffSoup。DTU 继续使用 MeshSuite 的几何评估流程。

从 MeshSuite 仓库根目录执行命令，后续步骤会复用前面设置的变量。导出输入需要对应方法的 MeshSuite Python/CUDA 环境。运行已打包的 Player 需要支持 Vulkan 的 NVIDIA 驱动，准备输入和启动脚本需要 NumPy、Pillow。用普通用户运行 Player。

## 1. 准备 Linux Player

**已有 Linux 包**：将整个包目录复制到服务器，保留 `Linux/` 下的目录结构，然后设置启动脚本和可执行文件的权限。

```bash
package_dir=/path/to/Linux
player="$package_dir/MeshSuiteNativeUE.sh"
chmod +x "$player" "$package_dir/MeshSuiteNativeUE/Binaries/Linux/MeshSuiteNativeUE"
```

**在服务器上打包**：如果服务器已安装 UE 5.8 和对应的 Linux C++ 工具链，可用下面的 UAT 命令。工具链安装见 [Epic 的 Linux 开发指南](https://dev.epicgames.com/documentation/en-us/unreal-engine/linux-development-quickstart-for-unreal-engine?application_version=5.8)。

```bash
ue_root=/path/to/UE_5.8
project="$PWD/unreal/MeshSuiteNativeUE/MeshSuiteNativeUE.uproject"
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/msue.XXXXXX")
mkdir -p "$build_dir/ddc"

env "UE-LocalDataCachePath=$build_dir/ddc" \
  bash "$ue_root/Engine/Build/BatchFiles/RunUAT.sh" BuildCookRun \
  -project="$project" -target=MeshSuiteNativeUE -platform=Linux \
  -clientconfig=Development -build -cook -map=/Engine/Maps/Entry \
  -CookOutputDir="$build_dir/cooked/Linux" -stage -pak -iostore \
  -stagingdirectory="$build_dir/stage" \
  '-AdditionalCookerOptions=-SkipZenStore -ddc=InstalledNoZenLocalFallback' \
  -unattended -nop4 -utf8output

player="$build_dir/stage/Linux/MeshSuiteNativeUE.sh"
```

项目已验证的路线是 **Windows 交叉打包 → Linux／RTX 4090／Vulkan 离屏运行**。Windows 打包命令见文末。上面的 Linux 本机打包命令尚未在本项目上完整实测。

**UE 5.4.4 Linux 安装版**使用下面的 UAT 参数。本机已通过 C++ 编译、shader cook 和 Linux 打包。对照结果应记录 Player 的 Unreal 版本。

```bash
ue_root="$HOME/Downloads/UnReal"
build_dir=$(mktemp -d "${TMPDIR:-/tmp}/msue54.XXXXXX")
cp -a "$PWD/unreal/MeshSuiteNativeUE" "$build_dir/"
project="$build_dir/MeshSuiteNativeUE/MeshSuiteNativeUE.uproject"

env "UE-LocalDataCachePath=$build_dir/ddc" \
  bash "$ue_root/Engine/Build/BatchFiles/RunUAT.sh" BuildCookRun \
  -project="$project" -target=MeshSuiteNativeUE -platform=Linux \
  -clientconfig=Development -build -cook -map=/Engine/Maps/Entry \
  -stage -pak -iostore -stagingdirectory="$build_dir/stage" -unattended -nop4 -utf8output

player="$build_dir/stage/Linux/MeshSuiteNativeUE.sh"
```

## 批量评估与 Unity 配对

先列出匹配的配置和 checkpoint，再用 Bonsai 验证两种部署。命令中的 `python` 应具备 NumPy、Pillow、PyTorch 和 LPIPS‑VGG。每个原生导出器默认使用同一解释器，可为不同方法指定 `--method-python METHOD=/path/to/python`。

```bash
python unreal/tools/batch_deployment.py --dry-run --datasets mipnerf360 tandt nerf_synthetic

python unreal/tools/batch_deployment.py --player "$player" \
  --methods mesh-splatting --scenes bonsai --stages quality --view DSCF5565 \
  --output-root outputs/unreal_smoke

python unreal/tools/batch_deployment.py --player "$player" \
  --methods mesh-splatting --scenes bonsai --compare-unity --resume \
  --output-root outputs/unreal_deployment
```

去掉 `--methods` 和 `--scenes` 后默认跑完整 Mip-NeRF 360。用 `--datasets mipnerf360 tandt nerf_synthetic` 扩展到全部三个数据集。Tanks and Temples 使用和 Unity 一致的 COLMAP 1-in-8 测试划分。NeRF-Synthetic 复用 Unity 相机重放生成器和官方完整测试集。CUDA 导出器可用 `--cuda-device`，UE Player 可用 `--graphics-adapter`，两个索引应根据各自设备枚举确认。`--prepare-only` 会导出 CUDA 参考和准备 Standard job。

`deployment_metrics.csv` 记录各场景、部署的指标和运行路径。`--compare-unity` 校验已有 Unity capture 的 checkpoint、部署类型、MSAA 和完整视角集合，用同一份 GT 与原生 CUDA 图重新评分。DiffSoup Standard 的配对还要求烘焙 atlas 的资产清单哈希一致。`deployment_gaps.csv` 记录每个场景的 Custom − Standard 画质差及 UE − Unity 的差值，`deployment_gap_means.csv` 记录相应的场景均值和参与计算的场景数。UE FPS 使用当前 Player 实测，跨引擎 FPS 对照应在同一 GPU、Vulkan 和窗口条件下重跑两边。

## 2. 从 checkpoint 导出 UE 输入

```bash
scene=bonsai
method=mesh-splatting
checkpoint=/path/to/point_cloud_state_dict.pt
dataset="data/mipnerf360/$scene"
run_root="outputs/unreal/$scene/$method"
input_dir="$run_root/input"
standard_extra=()

python unreal/tools/capture_mesh_splatting_batch.py \
  --config "configs/$method/mipnerf360/$scene.yaml" \
  --checkpoint "$checkpoint" --output "$input_dir"
```

已有导出包时，把 `input_dir` 指向解包后含 `batch.json` 的目录即可。用新的输出目录导出，保留原始输入。更换方法时，同时修改上面的 `method`、`checkpoint` 和导出脚本。

| 方法 | 导出脚本（位于 `unreal/tools/`） |
| --- | --- |
| MeshSplatting | `capture_mesh_splatting_batch.py` |
| Triangle Splatting | `capture_triangle_splatting_batch.py` |
| 2DTS | `capture_2dts_batch.py` |
| DiffSoup | `capture_diffsoup_batch.py` |

使用发布版图像。室内用 `images_2`，室外用 `images_4`，DiffSoup 的九个场景统一用 `images_4`。测试视角按 COLMAP 图像名排序，每 8 张取 1 张。

**只有 Standard DiffSoup 需要额外烘焙。** 用导出时的同一个 checkpoint，从训练视角生成一份 RGBA 纹理。

```bash
baked_asset="$run_root/baked.triasset"
python tools/bake_diffsoup_standard_asset.py \
  --checkpoint "$checkpoint" --dataset "$dataset" \
  --downscale 4 --output "$baked_asset"

standard_extra=(--baked-asset "$baked_asset")
```

## 3. 出图和评分

在运行 Player 的服务器上生成 Standard 的 `job.json`，其中的路径会指向本机文件。Custom 直接读取导出包和同一份 COLMAP 文件。

```bash
sparse="$dataset/sparse/0"
standard_job=$(python unreal/tools/prepare_standard.py \
  --input "$input_dir" --colmap-sparse "$sparse" \
  --output-root "$run_root/standard_job" "${standard_extra[@]}")

common=(--player "$player" --input "$input_dir" --colmap-sparse "$sparse")

python unreal/tools/run_deployment.py "${common[@]}" \
  --stage quality --deployment standard --standard-job "$standard_job" \
  --output-root "$run_root/quality/standard"

python unreal/tools/run_deployment.py "${common[@]}" \
  --stage quality --deployment custom \
  --output-root "$run_root/quality/custom"
```

首次可在出图命令末尾加 `--view DSCF5565`，先检查 Bonsai 的第一张。加 `--prepare-only` 可以只校验输入并生成任务。

出图命令会打印 PNG 路径。将下面的 `capture` 换成任一组结果的 `run_01/capture` 目录，用共享脚本对配对 PNG 计算 PSNR、SSIM 和 LPIPS-VGG。评分环境另需 PyTorch 和 `lpips`。

```bash
capture=/path/to/quality/result/run_01/capture
python tools/evaluate_deployment_images.py \
  --prediction "$capture/renders" --ground-truth "$capture/gt" \
  --with-lpips --lpips-net vgg --output "$capture/renders_metrics.json"
```

## 4. 在 SSH 会话中测 FPS

用 **`--fps-pacing engine`** 复用 AutoDL 验证过的离屏测速配置。这组命令把帧调度交给 UE 引擎，应用侧没有额外的两帧在途限制。Linux runner 自动选择 Vulkan。两种部署使用同一台机器、同一组输入和同一套测速参数。

```bash
python unreal/tools/run_deployment.py "${common[@]}" \
  --stage fps --deployment standard --standard-job "$standard_job" \
  --fps-pacing engine --output-root "$run_root/fps/standard"

python unreal/tools/run_deployment.py "${common[@]}" \
  --stage fps --deployment custom \
  --fps-pacing engine --output-root "$run_root/fps/custom"
```

每种部署独立启动 3 次 Player，取首、中、尾 3 个测试视角。每视角预热 60 帧，采样 180 帧。每次合并三个视角的帧间隔，再取三次运行的 P50 中位数，计算 `1000 / P50 ms`。计时期间关闭 VSync 和帧率上限，图像回读和写盘在计时之外。

FPS 阶段自动传入 `-ExecCmds="ShowFlag.Rendering 0"`，跳过 UE 默认世界的延迟渲染。仅使用 `-RenderOffscreen` 仍会渲染默认视口。MeshSuite 在独立的 RDG 中绘制目标纹理，画质任务保持原配置。Runner 会检查每次运行的 UE 日志，确认设置生效后才写入 `default_scene_rendering: false`。请使用能输出该控制台变量回执的 Development Player。汇总表中 `ue_fps_default_scene_rendering` 为空的旧记录未验证该设置，不能与新记录组成 Standard / Custom 对。

结果写入 `benchmark_summary.json`。记录 **`p50_fps`、`p90_fps`** 和每次运行的 **`wall_fps_including_view_drain`**。最后一项计入视角结束时等待 GPU 完成的时间。用 `--fps-pacing bounded` 可复跑两帧限制的对照组，省略 `--fps-pacing` 时也会进入该模式。可从结果中的 `frame_pacing` 区分两组。

UE 5.4.4 的 RHI 用等待 GPU 空闲来完成同步。使用 `--fps-pacing engine` 时，同步发生在每个测速视角的帧间隔采集完成后。

论文 Unity Player 使用窗口模式，并用 `Time.unscaledDeltaTime` 采集帧间隔。UE 离屏模式用 `OnBeginFrame` 墙钟。需要验证窗口模式时，加 `--fps-windowed` 并保留 `--fps-pacing engine`，UE 会在 viewport tick 读取引擎帧时钟。窗口模式需要服务器具备可访问的图形会话。AutoDL 已验证离屏，窗口初始化在该实例上因缺少图形会话失败。比较两边 FPS 时请注明 GPU、图形 API、窗口条件和帧调度设置。[Unity 采样代码](../unity/Assets/MeshSuite/Scripts/ColmapBatchCapture.cs) · [Unity 汇总代码](../tools/format_unity_metrics_report.py)

## 两种部署各画什么

两种部署的外层目标都使用 **2× MSAA**。Unity 和 UE 都请求 24 位深度。UE 还检查实际格式为 `D24S8`，以便在驱动选择其他深度格式时退出并提示。Unity 当前代码检查 2× MSAA，已有运行记录未报告实际深度格式。[Unity 渲染目标代码](../unity/Assets/MeshSuite/Scripts/ColmapBatchCapture.cs)

下表链接到 Unity 中对应的 Custom Shader。Standard 的 Unity 对照是 [静态顶点色](../unity/Assets/MeshSuite/Shaders/StandardVertexColorRaw.shader) 和 [纹理 alpha 裁切](../unity/Assets/MeshSuite/Shaders/StandardTextureCutoutRaw.shader)。

| 方法 | Standard UE | Custom UE |
| --- | --- | --- |
| 2DTS | 静态 SH-DC 顶点色和硬件深度测试 | [软覆盖、深度排序和 alpha 混合](../unity/Assets/MeshSuite/Shaders/MethodSpecificSplat.shader) |
| Triangle Splatting | 静态 SH-DC 顶点色和硬件深度测试 | [方法特定的覆盖规则、深度排序和 alpha 混合](../unity/Assets/MeshSuite/Shaders/TriangleSplattingMetalBaseline.shader) |
| MeshSplatting | 静态 SH-DC 顶点色和硬件深度测试 | [中心深度和 SH，宽高各 4× 渲染后做面积降采样](../unity/Assets/MeshSuite/Shaders/MeshSplatTerminalSolid.shader) |
| DiffSoup | 训练视角烘焙的 RGBA 纹理、alpha 裁切和硬件深度测试 | [alpha 测试、深度选择和实时 ColorMLP](../unity/Assets/MeshSuite/Shaders/DiffSoupMetal.shader) |

## Windows 交叉打包

在 Windows 安装 UE 5.8 的 Linux 目标组件和匹配的 Epic v26 交叉工具链，确认新开的 PowerShell 能读取 `LINUX_MULTIARCH_ROOT`。

```powershell
$buildOutput = Join-Path $env:TEMP ("MSUE_Linux_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\unreal\build_player.ps1 `
  -EngineRoot 'D:\UE_5.8' -TargetPlatform Linux -OutputDirectory $buildOutput
```

脚本会打印 Linux 包目录。复制整个目录到服务器，再按步骤 1 设置权限。需要在 Windows／D3D12 上运行时，将打包参数改为 `-TargetPlatform Win64`，并把脚本打印的 `.exe` 传给 `--player`。

感谢 MeshSuite 贡献者以及 2D Triangle Splatting、Triangle Splatting、MeshSplatting 和 DiffSoup 的作者公开实现。相关源码和许可证引用保留在对应的 Shader 文件中。
