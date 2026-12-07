# MixedWM38 晶圆缺陷识别

本项目使用 PyTorch 对 `52×52` 晶圆图进行多标签分类。模型输出对应 C2–C9 的 8 个缺陷分数。代码包括数据检查、去重、分层切分，以及 BaselineCNN 和 WaferDeformableCNN 的训练与评估。

## 准备数据

从 MixedWM38 数据源下载并解压 `Wafer_Map_Datasets.npz`，将其放到 `reference/archive/Wafer_Map_Datasets.npz`。`.npz` 中应包含 `arr_0` 晶圆图和 `arr_1` 标签。 [数据源与字段说明](https://github.com/Junliangwangdhu/WaferMap)

在装有 NumPy 和 PyTorch 的 Python 环境中，从项目根目录运行以下命令。近重复筛查使用 NumPy 2.0 或更高版本，PNG 复核图还需要 Pillow 和中文字体。

```powershell
python preprocess_wafer_dataset.py --seed 10
python others/train_baseline_cnn.py --epochs 40 --batch-size 128 --seed 10
python others/train_wafer_deformable_cnn.py --epochs 50 --batch-size 32 --seed 10
```

预处理会在 `data/` 生成清洗后的数据、Tensor 和切分索引。训练完成后会在同一目录保存最佳检查点。

## 审计与实验记录

```powershell
python others/inspect_cleaned_wafer_npz.py --split-indices data/splits.npz
python others/screen_wafer_near_duplicates.py
python others/review_wafer_near_duplicates.py
```

交接文档列出了各脚本的输入输出和已保存的实验结果。文档中的 `data/` 链接对应本地生成的产物，`reference/` 链接对应下载的数据说明及上游参考代码。 [项目交接文档](<handover document.md>)
