# EndoSERV

Absolute Monocular Endoscopic Localization via Real-to-Virtual Adaptation

利用已知三维模型、虚拟视图与单目视频估计相机位姿。仅供研究使用。

## V100 快速运行

在项目根目录执行，使用两张 GPU 和 ace0 环境。

```bash
cd /mnt/data/jywu/code/EndoSERV
export CUDA_VISIBLE_DEVICES=0,1
bash run_example.sh smoke
```

`smoke` 用 4 帧检查训练、定位和权重加载。`full` 用 100 帧初始化，再定位 6 帧。输出保存在 `scratch/replay.*`。`bash verify_v100.sh` 运行单元测试和模型对照。以上脚本依赖 V100 上的数据。

## 环境和权重

先安装匹配的 PyTorch 和 torchvision，在项目根目录解压单独提供的权重包。

```bash
tar -xf ../v100_recovery.tar
sha256sum --quiet -c recovery/SHA256SUMS
python -m pip install -e '.[opencv]'
python -m unittest discover -s tests -v
```

环境参考 Python 3.8、PyTorch 2.0、torchvision 0.15、timm 0.6.7。渲染使用 Open3D，纹理生成使用 diffusers。病例数据、扩散模型和原生 DSAC* 扩展需单独准备。

## 配置

| 配置 | 用途 |
|---|---|
| `recovery/route.json` | 路线定位，100 帧窗口，ACE 灰度细化 |
| `recovery/phantom.json` | 仿体定位，用全图库初始化 |
| `configs/animal_unet.json` | U-Net 细化，输入 320×256 |
| `recovery/offline.json` | 离线训练和纹理生成 |
| `configs/offline_strict.json` | 仅接受完整的八张配对纹理 |

命令执行时会保存展开的 `*.settings.json`。所有路径相对项目根目录解析。`configs/` 下其余配置依赖 V100 的数据目录。

## 输入

```text
case/
  gallery/
    rgb/000000.png
    poses/000000.txt
    calibration/000000.txt
    depth/000000.npy
  real/
    rgb/000000.png
    calibration/000000.txt
  reference/000000.txt
```

- 图像按自然文件名排序。支持 `0001_color.png` 对应 `0001.txt`。图像使用 RGB，ACE 编码器接收归一化灰度。工作分辨率为宽 640、高 480。
- 内参是原始图像对应的 3×3 针孔矩阵或单个焦距，后者将图像中心作为主点。先对畸变图像做标定与去畸变。缩放图像时程序同步缩放内参。
- 虚拟位姿是 4×4 camera-to-model 矩阵，OpenCV 相机坐标的右、下、前分别为正 X、Y、Z。所有图使用同一模型坐标系和尺度。不要直接套用未转换的 Unity 坐标。
- 深度是同名二维浮点 NPY 或单通道 PNG。要求与虚拟图对齐，非正值和非有限值作为无效区域。只有 OnlineAug 消费深度。真实帧加载器不读 pose，reference 仅供评估。
- 路线模式按中心线顺序排列视图，每个位置的五个扰动视角相邻。默认 200 个位置，合计 1000 张。仿体模式用该序列完整虚拟集合初始化。跨病例时新建 Session。

## 渲染与离线训练

有原始虚拟渲染时可直接使用。可选的 `tools.render` 使用 Open3D 射线投射产生针孔 RGB 和深度，光照与原 Unity 材质不同。中心线输入为每行三个坐标、空白分隔的文本。也可以通过 `--poses` 给出 N×4×4 的 NPY 渲染轨迹。下面设定每个模型单位为 1 mm，仅用于已确认毫米制的模型。

```bash
~/anaconda3/envs/endogslam/bin/python -m tools.render \
  --mesh case/airway.obj --centerline case/route.txt --K case/K.txt \
  --mm-per-unit 1 --out case/gallery
```

离线阶段支持按提示词命名的纹理缓存，也支持命名为 real1 至 real8 的历史配对目录，文件名须与源虚拟图相同。优先使用核对过的存档配对。有完整缓存时跳过生成命令，直接将缓存根目录传给 `--textures`。新建纹理时，V100 默认模型目录为 `../diffuseMix/models`，迁移后可用 `--model` 指定本地模型。

```bash
export PATH="$HOME/anaconda3/envs/ace0/bin:$PATH"
~/anaconda3/envs/nwm/bin/python -m endoserv textures \
  --config recovery/offline.json --gallery case/gallery \
  --out case/textures
python -m endoserv offline --config recovery/offline.json \
  --gallery case/gallery --textures case/textures --out case/pretrain
```

生成和训练各自写出 `texture_sources.jsonl`，按源图和序号标记 `cache`（已有文件）、`instruct_pix2pix`（本次扩散生成）或 `source_aug`（源图增强）。默认在缺失、损坏、纯黑或被过滤时，用原始虚拟图单独生成确定性备用纹理，保存到输出目录的 `source_aug/`。两阶段使用相同的图像顺序与种子时，备用图可重复生成。原始缓存保持不变。

**仅使用完整配对纹理时**，把生成与训练命令中的配置都换成 `configs/offline_strict.json`，并核对缓存来源。严格模式不启用备用增强，也无法从文件名证明旧图的生成方法。含有备用图的实验应单独标注。

默认训练 1,000,000 步，Adam 学习率 1e-4。每 1,000 步保存 offline.pt、encoder.pt、head.pt，可通过 `--resume case/pretrain/offline.pt` 续训。合并多个场景前须确认坐标系和训练协议。使用新编码器时复制一份 route 或 phantom 配置并把 encoder 改为 case/pretrain/encoder.pt。若要恢复同一模型坐标系的头部，再显式设置 head。默认使用预训练编码器，并为当前病例新建坐标头。

## 在线适配和评估

```bash
python -m endoserv run --config recovery/route.json \
  --gallery case/gallery --real case/real --initial 50 \
  --out case/predictions.jsonl --save case/session.pt
python -m endoserv evaluate --predictions case/predictions.jsonl \
  --truth case/reference --mm-per-unit 1
python -m tools.frozen --config recovery/route.json --model case/session.pt \
  --real case/real --start 100 --out case/frozen.jsonl
```

- 将 50 换成实际人工确认的零基图库索引。仿体改用 recovery/phantom.json，省略 initial。初始化窗口后的帧才进入输出。CLI 要求新的预测文件名。frozen 固定最终参数重放，不能替代因果在线评估。
- 默认逐帧回放。加 `--live-fps 25` 模拟实时采集，推理只取最新待处理帧，适配仍使用按采集顺序滚动的所有帧。实际摄像头采集、设备显示与医院系统未接入。
- `--interactive` 在告警时打印候选文件路径，输入确认索引或回车跳过。可用 `--restart decisions.json` 回放已有人工选择，例如 `{"2023": 77}`。键是原始帧 ID，保留前导零。人工选中的重启位姿另存为 restart_pose，当前帧算法预测保留在 pose 字段，随后更新选定区域。没有使用真值选择候选。
- 每行包含帧 ID、顺序索引、位姿、最终内点数、候选数、模型版本、告警与触发标记。失败写 null。评估无事后对齐，报告逐帧平移误差、连续有效帧间旋转误差、均值、总体标准差、失败数和无参考帧数。跳帧、缺失或失败不会被跨越计算相邻 RPE。必须按实际标定给出毫米换算。
- 可通过配置关掉 online_aug、adapt_transfer，或打开 whole_gallery。离线 `--no-textures` 跳过纹理与对齐项。


[模型与参数](PROVENANCE.md) · [验证记录](VALIDATION.md)
