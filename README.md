# TMJ-CBCT-Segmentation

**Project 03 · Automatic Segmentation of Temporomandibular Joint from CBCT Images Based on 3D UNet**

输入三维 CBCT，输出能与原始影像叠加的 NIfTI 分割掩膜。模型使用 PyTorch 3D U-Net、编码器与解码器之间的跳跃连接、Dice 与交叉熵混合损失。项目保留单侧 ROI 基线，并提供无需人工标注即可推理的双侧整卷模式。

![二分类合成测试卷的轴位、冠状位和矢状位对照](docs/synthetic_00.png)

上排为合成参考掩膜，下排为 20 轮训练后的预测。轴位图中，预测轮廓略超出两个区域之间的凹陷边缘。这是查看边界误差的示例，未使用患者影像。

## 先确定实验要回答的问题

| 实验 | 模型输入 | 测试单位 | 可以回答的问题 |
|---|---|---|---|
| `--mode full` | 整卷 CBCT，滑动窗口覆盖整个视野 | 每位患者一卷 | 不给关节位置，能否自动找到并分割两侧关节？ |
| `--mode roi` | 根据参考标注裁剪的单侧 ROI | 每侧关节一个样本 | 已知关节位置时，边界分割有多准确？ |

两组的输入范围与统计单位不同。分别报告结果，避免把标注辅助的 ROI 分数当作全自动分数。

**标签约定。** [公开数据集说明](https://github.com/Henryblankwu/TMJ-CBCT-Segmentation-Data)只定义了 `-L` 和 `-R` 为左右侧。单凭文件名无法判断结构类别。数据限非商业研究和教学使用，请按来源要求引用。

- 默认 `--classes 2` 将正整数掩膜合为 TMJ 前景，报告整体结果。不能据此得出髁突或关节窝单独的精度。
- 仅当标注规范确认每侧都有 `0 背景、1 下颌髁突、2 关节窝` 时，使用 `--classes 3`。程序检查数值集合，无法替代对类别含义的人工确认。模型有三个输出通道，分别统计两种前景结构。

## 本地自检

在仓库根目录运行。建议使用独立的 Python 3.12 环境，GPU 环境请先安装适配本机的 PyTorch。

```bash
python -m pip install -r requirements.txt
python verifier/v1/check_all.py
python -m unittest discover -s tests -v
python scripts/run_smoke_test.py
```

前两组检查覆盖模块、空间变换、双侧保留、三分类训练、无标注预测及测试集隔离。最后一条命令训练小型二分类模型，使用 6 卷合成数据，按 4/1/1 划分。合成实验只检验实现，真实 CBCT 性能仍待验证。详见[运行记录](verifier/runs/2026-12-22.md)。

## 准备数据与检查对齐

每位患者一个目录。例如 `data/raw/P001/` 下放置 `image.nii.gz`、`P001-L.nii.gz` 和 `P001-R.nii.gz`。已有 NIfTI 文件可跳过下载和 DICOM 转换。

```bash
# 可选，先下载少量数据核查文件格式及坐标
python -m src.data.download_dataset --out data/raw --patients 5
python -m src.data.dicom_to_nifti --raw-dir data/raw

# 全自动实验，要求空的输出目录
python -m src.data.preprocess --raw-dir data/raw --proc-dir data/full --mode full --classes 2 --preview
```

1. **检查原始几何。** 转换器支持同一序列、规则间距的单帧 DICOM。按切片位置沿法向量排序，使用每层的灰度变换并将 LPS 转为 RAS。默认跳过已有影像。若旧文件由仅按文件名排序的转换器生成，请保留原件并在新目录重建。缺少空间信息、混合序列或重复切片需要先处理。
2. **检查标注。** 影像重采样到 0.4 mm 各向同性 RAS 网格，灰度截断至 [-1000, 2000] 后按整卷做 z-score。标注通过自身仿射矩阵以最近邻映射到影像网格。查看每例的 `alignment.png`，再用 3D Slicer 逐层确认两侧和边界。三个切面不能排除所有配准错误。空间单位未声明时按 mm 解释。
3. **核对样本。** 查看 `dataset.json` 中实际纳入与跳过的名单。整卷模式需要双侧标注，缺少一侧时跳过该例。标注重叠、超出视野或重采样后丢失结构时停止。单侧模式允许只有一侧，使用 16 体素边距，并修正裁剪与填充后的原点。
4. **保护数据。** 仅在本地保留扫描、标注、预览、患者划分与权重。整卷采用未压缩的 .nii 方便内存映射，单卷影像和标签约占 5 × 体素数个字节。勿提交任何真实患者资料。

## 训练、验证与测试

```bash
# 在通过质控的队列上先检查内存开销。正式实验请使用新输出目录
python -m src.train --proc-dir data/full --out outputs/pilot --patch 64 --batch-size 1 --workers 0 --steps 2 --epochs 1

# 正式训练示例，按显存调整 patch 与 batch
python -m src.train --proc-dir data/full --out outputs/full --patch 96 --batch-size 2 --steps 250 --epochs 200

# 模型与参数固定后，才运行留出测试
python -m src.evaluate --proc-dir data/full --ckpt outputs/full/best_model.pt --out outputs/full/test
```

为兼容内存或进程预算有限的机器，默认使用 `--workers 0`。本地支持进程间通信且内存充足时可调高。

训练按照患者划分，随机种子 42，验证集与测试集各约 15%，至少需要三位符合条件的患者。仅训练阶段使用前景过采样、随机翻转、旋转、亮度和噪声增强。AdamW 配合预热、余弦退火及可选 CUDA 混合精度。每轮默认更新 250 次，旧版的 250 指每个样本重复次数，两种训练预算不同。

验证时对完整 ROI 或整卷使用重叠 50% 的高斯加权滑动窗口，以各样本、各前景类别的平均 Dice 选择权重。单侧 ROI 对每类保留最大连通域，整卷不做全局最大连通域过滤，以免删掉另一侧。默认连续 30 轮无提升就早停。

| 产物 | 用途 |
|---|---|
| `split.json`、`best_model.pt` | 保存训练、验证和测试 ID，以及最优模型与配置。新权重评估时拒绝名单变化。旧权重缺少名单，仅能按原配置重建，需自行核对原队列 |
| `train_log.json` | 逐轮损失、各类验证 Dice、学习率、用时及 CUDA 峰值分配字节数 |
| `test_metrics.csv`、`test_metrics_summary.json` | 逐例及各类 Dice、IoU、HD95、ASD，均值、总体标准差、有效数与空预测数 |
| `<case>/pred.nii.gz` | 批量测试在预处理网格上的掩膜，适合与对应的预处理影像叠加 |

HD95 与 ASD 使用两个方向的最近表面体素中心距离合并后计算，单位为 mm。若某一真值结构完全漏检，其 Dice 和 IoU 为 0，距离记为 JSON `null`，并计入缺失数。整卷中仅漏掉一侧时，整体 Dice 可能掩盖错误，应复核双侧叠加图。

## 对未标注的 CBCT 推理

```bash
python -m src.predict --raw --image data/unseen/scan.nii.gz --ckpt outputs/full/best_model.pt --out outputs/unseen
```

`--raw` 只接受整卷模型。程序仅用影像执行预处理、推理和最近邻反变换。用原始扫描打开 `scan_pred.nii.gz` 检查位置，`scan_vis.png` 展示模型网格的轴位、冠状位和矢状位。可选的 `--label` 必须是匹配的完整参考掩膜，只用于预测后的评估与绘图。

## 复现单侧 ROI 基线

```bash
python -m src.data.preprocess --mode roi --classes 2 --proc-dir data/roi --preview
python -m src.train --proc-dir data/roi --out outputs/roi
python -m src.evaluate --proc-dir data/roi --ckpt outputs/roi/best_model.pt --out outputs/roi/test
python -m src.predict --image data/roi/P001_L/image.nii.gz --label data/roi/P001_L/label.nii.gz --ckpt outputs/roi/best_model.pt --out outputs/roi/example
```

示例 ID 请换为实际病例。不同模式可能纳入不同患者。对照实验应先固定共同患者名单，核对两份划分文件，记录各自病例数与评价单位。使用新目录重新预处理旧数据，保留[旧版合成测试记录](verifier/runs/2026-10-07.md)供追溯。

本项目用于毕业设计与研究。尚未在独立真实队列上确认性能，不能用于临床决策。
