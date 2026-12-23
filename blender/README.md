# Blender 部署与评估

用已有的 MeshSuite checkpoint，在 **Linux + Vulkan** 上跑 Standard Blender 和 Custom Blender，输出画质指标和 FPS。单场景入口支持 Mip-NeRF 360 的 2DTS、Triangle Splatting、MeshSplatting 和 DiffSoup。使用已归档的 UE 对照批次时，还能跑 Tanks and Temples、NeRF-Synthetic、triangle-splatting-game-engine 和 2dts-opaque。

下面的命令在 **MeshSuite 仓库根目录**执行。先改示例中的 Blender、数据集和 checkpoint 路径，后面的命令会复用这些变量。

## 1. 准备 Blender

- 用 **Blender 5.3.1** 和支持 Vulkan 的 NVIDIA 驱动。
- 启动脚本需要 **Python 3.11 或更新版本**。计算画质指标还需要 NumPy、Pillow、PyTorch 和 `lpips`。
- 跑 2DTS 或 Triangle Splatting 时，系统需要能执行 `c++`。脚本会自动编译 Linux 排序库。
- 纯 SSH 可以出图、评分和测离屏吞吐。窗口 P50 FPS 需要图形会话，Blender 视口尺寸要与测试分辨率一致。

先确认 Blender 识别到了实际用来测试的 GPU。输出应包含 `VULKAN` 和 GPU 名称。

```bash
blender=/path/to/blender-5.3.1-linux-x64/blender

nvidia-smi --query-gpu=name,driver_version --format=csv
"$blender" --background --factory-startup --gpu-backend vulkan --python-exit-code 5 \
  --python-expr 'import gpu; gpu.init(); print(gpu.platform.backend_type_get(), gpu.platform.renderer_get()); assert gpu.platform.backend_type_get() == "VULKAN"'
```

## 2. 准备输入

可以直接复用 UE 的原生导出包。将 `input_dir` 指向含 `batch.json` 和 `resolved_config.json` 的目录，并使用同一场景的 COLMAP `sparse/0`。手头只有 checkpoint 时，在对应方法的 MeshSuite Python/CUDA 环境里先导出。下面以 Bonsai 的 MeshSplatting 为例。

```bash
scene=bonsai
method=mesh-splatting
dataset="$PWD/data/mipnerf360/$scene"
checkpoint=/path/to/point_cloud_state_dict.pt
input_dir="$PWD/outputs/blender_inputs/$scene/$method"
exporter="capture_${method//-/_}_batch.py"
export_args=()
if [[ "$method" == diffsoup ]]; then
  export_args=(--image-dir images_4)
fi

python "unreal/tools/$exporter" \
  --config "configs/$method/mipnerf360/$scene.yaml" \
  --checkpoint "$checkpoint" --output "$input_dir" "${export_args[@]}"
```

换方法时修改 `method` 和 `checkpoint`。`method` 可填 `2dts`、`triangle-splatting`、`mesh-splatting` 或 `diffsoup`。数据放在其他位置时，同时改导出配置的 `dataset.root` 和命令中的 `dataset`，保证导出和出图读的是同一份数据。

使用数据集发布的图像，室内用 `images_2`，室外用 `images_4`，DiffSoup 九个场景都用 `images_4`。测试视角按 COLMAP 图名排序，每 8 张取 1 张。

**DiffSoup 还需要一份 Standard 用的烘焙纹理。** 可以复用同一 checkpoint 已有的 `.triasset`。如果还没烘焙，用同一个 DiffSoup checkpoint 和训练视角导出一次。

```bash
baked_asset="$PWD/outputs/blender_inputs/$scene/diffsoup/baked.triasset"
python tools/bake_diffsoup_standard_asset.py \
  --checkpoint "$checkpoint" --dataset "$dataset" --downscale 4 --output "$baked_asset"
```

## 3. 出图和评分

脚本从输入包读取方法，一次生成 Standard 和 Custom 两组图。先用 Bonsai 的 `DSCF5565` 检查能否出图。

```bash
common=(--blender "$blender" --input "$input_dir" --colmap-sparse "$dataset/sparse/0"
        --scene "$scene" --output "$PWD/outputs/blender" --expected-gpu 'RTX 4090')
if [[ "$method" == diffsoup ]]; then
  common+=(--baked-asset "$baked_asset")
fi

python -B blender/tools/run_deployment.py "${common[@]}" \
  --stage quality --view DSCF5565 --skip-metrics
```

用其他 GPU 时改 `--expected-gpu`。用其他场景时，把 `--view` 换成该场景的测试图名。确认单张出图后，去掉 `--view` 和 `--skip-metrics`，即可出完整测试集并计算 PSNR、SSIM 和 LPIPS-VGG。

```bash
python -B blender/tools/run_deployment.py "${common[@]}" --stage quality
```

评分默认使用 CPU。需要用 CUDA 时加 `--lpips-device cuda:0`。评分依赖装在另一个 Python 环境时，用 `--metrics-python /path/to/python` 指定。

每次运行会打印一个新目录。`quality/gt` 是原图，`quality/native` 是 Python/CUDA 参考图，`quality/standard` 和 `quality/custom` 是 Blender 出图。`*_metrics.json` 记录画质分数。

## 4. 测 FPS

**有图形会话时测窗口 P50 FPS。** 每种部署独立跑三次，每次取首、中、末三个测试视角。每视角预热 60 帧、测 180 帧。每次运行先合并三个视角的帧间隔求 P50，再取三次 P50 的中位数，用 `1000 / P50 ms` 换算 FPS。

```bash
python -B blender/tools/run_deployment.py "${common[@]}" --stage fps
```

计时包括空视口的重绘和窗口交换，每帧只提交一次 MeshSuite 绘制。结果留在离屏目标里，图像回读和写盘在计时之外。一次跑画质和窗口 FPS 可用 `--stage all`。

Unity、UE 和 Blender 的窗口测速都显式关闭 VSync。

**只有 SSH 时可以测离屏吞吐。** 这个数值计入每个视角结束时等待 GPU 完成的时间，报告时标为离屏吞吐。

```bash
python -B blender/tools/run_deployment.py "${common[@]}" --stage fps --fps-surface offscreen
```

两种测速都写 `benchmark_summary.json`，其中包含 GPU、Blender 版本、视角和测速模式。窗口模式的主指标是 `fps_viewport_p50`，离屏模式是 `fps_including_drain`。各轮测试也会保存测速样图。

## 5. 复用 UE 对照批次

已有 `outputs/unreal_comparison/ue_deployments.csv`，并保留对应的 UE 相机任务、GT 和 Unity 资产时，可直接运行批次。需要 Python 3.11 或更新版本。删除 `--scenes bonsai` 会执行参考表中的全部场景。

```bash
python -B blender/tools/benchmark_campaign.py \
  --blender "$blender" --metrics-python /path/to/metrics/python \
  --gpu 1 --scenes bonsai --output outputs/blender_benchmark
python -B blender/tools/summarize_campaign.py --output outputs/blender_benchmark
```

GPU 编号由 Blender 的 `--gpu-device help` 和 `nvidia-smi` 核对。批次沿用 UE 的相机、分辨率和测试视角顺序。几何缓冲区来自相同 checkpoint 的 Unity TriAsset。结果记录实测的 Blender 画质、FPS 和每组 Custom − Standard 指标，并与已有的 UE 和 Unity 指标配对。测速前检查 CUDA 进程，测速期间每秒采样两张 GPU 的进程。通过进程检查后，批次写入 `fps/session.txt`，续跑会跳过这组结果。两个数据源使用的抗锯齿、深度缓冲和计时方式见报告。

## 各方法怎么画

| 方法 | Standard Blender | Custom Blender |
| --- | --- | --- |
| 2DTS | 静态顶点色，不透明绘制，硬件深度测试 | Vertex SH、软覆盖和按深度顺序做透明混合 |
| Triangle Splatting | 静态顶点色，不透明绘制，硬件深度测试 | Vertex SH、原方法的覆盖规则和按深度顺序做透明混合 |
| MeshSplatting | 静态顶点色，不透明绘制，硬件深度测试 | Vertex SH，按三角形中心深度判断遮挡，宽高各放大 4 倍渲染后取面积平均 |
| DiffSoup | 训练视角烘焙的 RGBA 纹理，按 alpha 裁切并做硬件深度测试 | 按 alpha 裁切并做硬件深度测试，逐像素运行 ColorMLP |

画质目标用 `RGBA32F`，测速目标用 `RGBA8`。Blender 的 Python GPU 路径使用单采样和 `D32F+S8`，透明混合从远到近提交。对比 Unity 或 UE 的 FPS 时，注明 GPU、图形后端和测速模式。

## 验收记录

四种方法均在 **Linux／RTX 4090／Vulkan／Blender 5.3.1** 上通过 Standard、Custom 小样出图和短程离屏测速。与 Windows／RTX 5060 Ti／Vulkan 的同输入小样逐像素对照，8 张里有 6 张完全相同，另外两张合计只有 4 个像素相差一个 8 位色值。Linux 的场景画质和离屏吞吐汇总在批次生成的 `blender_summary.md`。
