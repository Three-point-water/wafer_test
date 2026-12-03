# MixedWM38 晶圆缺陷识别项目交接文档

更新日期 2026-11-24

项目使用 PyTorch 对 MixedWM38 晶圆图做多标签分类。现已完成数据审计、清洗、分层切分、跨集近重复筛查与图像复核，以及 BaselineCNN 和 WaferDeformableCNN 的训练与测试。工作区已有训练数据和两个模型的最佳检查点，可直接复用。[数据集说明](reference/WaferMap/README.md)

## 数据处理与复核

- 原始数据包含 **38,015** 张 `52×52` 晶圆图。像素值 `0`、`1`、`2` 分别表示空白、测试通过、测试失效。标签按 C2 到 C9 排列，每条是 8 位二值向量，全零代表正常，多个 `1` 代表混合缺陷。数据共有 38 种标签组合。[原始数据](reference/archive/Wafer_Map_Datasets.npz) · [标签与索引说明](reference/archive/Description.pdf)
- 原始审计发现 105 张图含像素值 `3`，共 214 个异常像素。完全重复图有 1,023 组，其中 319 组会跨过原仓库的完整 80/20 切分。清洗先剔除这 105 条异常样本，再从剩余样本中移除 1,020 条完全重复项，每组保留原始行号最小的一条。[原始审计](others/audit_wafer_npz.py) · [清洗](others/clean_wafer_npz.py)
- 清洗后保留 **36,890** 条样本及全部 38 种标签组合。用固定种子 `10` 按完整的 8 位标签组合做 80/10/10 分层，训练、验证、测试分别有 **29,512 / 3,689 / 3,689** 条，三个集合均覆盖 38 种组合。复审中异常像素、文档标签不一致、跨集索引重叠及跨集完全重复图均为 0，包含旋转或镜像后完全相同的情况。[切分脚本](others/prepare_wafer_tensors.py) · [清洗后审计](others/inspect_cleaned_wafer_npz.py)
- 近重复筛查允许每轴平移最多 1 像素，要求有效晶粒并集上的差异率不超过 2%，失效区域交并比至少为 85%。当前切分有 **6 对**候选，训练／验证 3 对、训练／测试 2 对、验证／测试 1 对。对照图显示每对相差 1 至 38 个晶粒，符合轻微扰动特征。当前实验保留了这些样本，样本来源仍待确认。[筛查报告](data/near_duplicates.json) · [对照图示例](data/near_duplicate_review/pair_04_train_test_34873_34870.png)

## Python 文件说明

### 根目录脚本

项目根目录包含一键预处理和两个模型训练入口。

| 文件 | 用途与输入输出 |
| --- | --- |
| [preprocess_wafer_dataset.py](preprocess_wafer_dataset.py) | 一键检查、审计和清洗原始数据，再编码 Tensor 并生成 80/10/10 分层切分。 |
| [train_baseline_cnn.py](train_baseline_cnn.py) | 用两层 `Conv2d → BatchNorm → ReLU`、一次最大池化、全局平均池化和线性层实现 BaselineCNN。提供两个模型共用的数据加载、训练、评估和保存逻辑。默认输出 `data/baseline_cnn.pt`。 |
| [train_wafer_deformable_cnn.py](train_wafer_deformable_cnn.py) | 复刻 WaferMap 的五层模型。每层先学习偏移并做逐通道双线性重采样，再做 `3×3` 卷积、BatchNorm 和 ReLU，输出通道数依次为 `32、64、128、256、128`。入口将现有独热 Tensor 恢复为单通道 `0/1/2` 像素值。默认输出 `data/wafer_deformable_cnn.pt`。 |

### `others/` 辅助脚本

此目录中的脚本可单独运行，用于分步预处理、清洗后复审、近重复筛查与可视化，以及可变形 CNN 的早停训练。

| 文件 | 用途与输入输出 |
| --- | --- |
| [others/inspect_wafer_npz.py](others/inspect_wafer_npz.py) | 快速查看原始 `.npz` 的字段、形状、像素频数和标签分布。`--index` 指定要预览的样本。也提供辅助脚本共用的缺陷名称。 |
| [others/audit_wafer_npz.py](others/audit_wafer_npz.py) | 检查异常像素、标签、完全重复图及旋转或镜像匹配。可审计参考代码切分或通过 `--split-indices` 指定实际切分，提供清洗和复审共用的加载与检查函数。 |
| [others/clean_wafer_npz.py](others/clean_wafer_npz.py) | 从原始数据剔除含值 `3` 的图并去重，输出 `data/Wafer_Map_Datasets_cleaned.npz`。遇到未知像素值、无效标签或重复图标签冲突时停止导出。 |
| [others/prepare_wafer_tensors.py](others/prepare_wafer_tensors.py) | 将清洗后的图像编码为三通道 Tensor，按完整标签组合分层，输出 `data/wafer_tensors.pt` 和 `data/splits.npz`。 |
| [others/screen_wafer_near_duplicates.py](others/screen_wafer_near_duplicates.py) | 读取清洗数据和切分索引，按差异率、失效区域交并比和平移范围筛查跨集近重复，输出 `data/near_duplicates.json`。 |
| [others/inspect_cleaned_wafer_npz.py](others/inspect_cleaned_wafer_npz.py) | 打印清洗后数据结构、8 类缺陷和 38 种组合的样本数，通过原始行号核对标签。传入 `--split-indices` 后检查实际切分的跨集重复。 |
| [others/review_wafer_near_duplicates.py](others/review_wafer_near_duplicates.py) | 读取筛查报告，逐对复算指标并打印原始索引、清洗后索引和变化类型。在 `data/near_duplicate_review/` 生成参考图、对齐图和差异图组成的 PNG。 |
| [others/train_wafer_deformable_cnn_early_stopping.py](others/train_wafer_deformable_cnn_early_stopping.py) | 用验证宏平均 F1 控制早停。默认最多训练 80 轮，连续 10 轮未超过 `0.0001` 的改善量时提前结束。测试使用最佳验证检查点，默认保存到 `data/wafer_deformable_cnn_early_stopping.pt`。 |

### WaferMap 上游参考脚本

`reference/WaferMap/` 中的三个 Python 文件是上游 Keras/TensorFlow 参考代码，供核对模型结构和采样细节。

| 文件 | 用途 |
| --- | --- |
| [trian_mutil_label.py](reference/WaferMap/trian_mutil_label.py) | 定义原始五层网络、训练超参数及整条标签完全匹配指标。原脚本使用 80/20 切分，再各取前 1,000 条训练和验证。 |
| [layers_train.py](reference/WaferMap/layers_train.py) | 定义 `ConvOffset2D_train`，用卷积预测偏移，重排通道后调用双线性采样函数。 |
| [deform_conv.py](reference/WaferMap/deform_conv.py) | 实现偏移网格、坐标裁剪和双线性插值，包含 TensorFlow 批处理及 NumPy/SciPy 参考函数。 |

## 当前数据产物

| 产物 | 内容 |
| --- | --- |
| [Wafer_Map_Datasets_cleaned.npz](data/Wafer_Map_Datasets_cleaned.npz) | `arr_0` 为 `int32` 图像 `(36890, 52, 52)`，`arr_1` 为 `int32` 标签 `(36890, 8)`，`original_indices` 记录每条样本在原始数据中的行号。 |
| [wafer_tensors.pt](data/wafer_tensors.pt) | `images` 为 `uint8` 三通道图像 `(36890, 3, 52, 52)`，`labels` 为 `float32` 标签 `(36890, 8)`。还包含 `original_indices`、`splits` 和 `seed`。 |
| [splits.npz](data/splits.npz) | `train`、`val`、`test` 三组索引，用于审计和筛查。两份切分索引已核对一致。 |
| [baseline_cnn.pt](data/baseline_cnn.pt) 与 [wafer_deformable_cnn.pt](data/wafer_deformable_cnn.pt) | 保存最佳模型权重、选中轮次、训练与验证历史、测试指标和该次运行配置。 |

切分索引使用从 0 开始的清洗后行号，回查原始 `.npz` 时通过 `original_indices` 转换。训练脚本读取 `wafer_tensors.pt` 内的 `splits`。重做切分时，`preprocess_wafer_dataset.py` 和 `others/prepare_wafer_tensors.py` 都会同时生成两份文件，供训练与审计使用。

## 已保存的模型结果

两个模型都输出 8 维 logits，使用 `BCEWithLogitsLoss`，以固定概率阈值 `0.5` 计算预测。按验证集宏平均 F1 选择检查点，并用验证损失处理并列。下表取自当前检查点，在现有测试集上重载复算一致。

| 检查点记录 | BaselineCNN | WaferDeformableCNN |
| --- | ---: | ---: |
| 训练轮数／最佳轮次 | 40／38 | 50／50 |
| 批大小 | 64 | 32 |
| 优化器／初始学习率 | Adam／0.001 | Nesterov SGD／0.0001 |
| 最佳验证宏平均 F1 | 0.8161 | 0.9123 |
| 测试 BCE 损失 | 0.2132 | 0.0849 |
| 测试宏平均 F1 | 0.8197 | 0.9468 |
| 测试 8 位标签完全匹配率 | 46.54% | 88.15% |
| C4 边缘局部缺陷测试召回率 | 0.00% | 90.83% |
| C7 近全片缺陷测试召回率 | 100.00% | 64.29% |

两次训练均用种子 `10`。可变形模型的 SGD 动量为 `0.9`，学习率按更新步数做逆时间衰减，系数为 `1e-6`。C4 和 C7 在测试集分别有 1,200 和 14 条正例。表中结果对应当前含近重复候选的切分、单次种子和各自的训练配置。[基线检查点](data/baseline_cnn.pt) · [可变形模型检查点](data/wafer_deformable_cnn.pt)

## 运行与复现

已验证环境为 Windows、Python `3.10.21`、NumPy `2.2.6`、PyTorch `2.14.0+cu126`、Pillow `12.3.0`，训练使用 RTX 2050。近重复筛查要求 NumPy 2.0 或更高版本，绘制 PNG 使用 Pillow 和微软雅黑，可用 `--font` 指定其他中文字体。以下命令从项目根目录运行。

```powershell
$waferPython = 'E:\app\anaconda3\envs\test\python.exe'
& $waferPython preprocess_wafer_dataset.py --seed 10
& $waferPython others/inspect_cleaned_wafer_npz.py --split-indices data/splits.npz
& $waferPython others/screen_wafer_near_duplicates.py
& $waferPython others/review_wafer_near_duplicates.py
```

如需分步运行预处理，可依次执行以下四条命令。

```powershell
& $waferPython others/inspect_wafer_npz.py
& $waferPython others/audit_wafer_npz.py
& $waferPython others/clean_wafer_npz.py
& $waferPython others/prepare_wafer_tensors.py --seed 10
```

已有 `data/wafer_tensors.pt` 时可直接运行训练。以下命令使用当前检查点记录的超参数，输出另存为带 `_repro` 后缀的文件。基线脚本当前 `--batch-size` 默认是 `128`，复现这次结果需显式传入 `64`。基线 `--epochs` 的实际默认值为 `40`，帮助文字仍写着 `10`。

```powershell
& $waferPython train_baseline_cnn.py --epochs 40 --batch-size 64 --learning-rate 0.001 --seed 10 --checkpoint data/baseline_cnn_repro.pt
& $waferPython train_wafer_deformable_cnn.py --epochs 50 --batch-size 32 --learning-rate 0.0001 --momentum 0.9 --lr-decay 1e-6 --seed 10 --checkpoint data/wafer_deformable_cnn_repro.pt
```

## 提案中待完成的工作

- 将复核确认的近重复样本按组放入同一个子集，重新分层、审计和评估。现有文件提供原始行号，确认同一实体晶圆或 GAN 来源需要额外记录。
- 实现提案中的 `torchvision.ops.DeformConv2d` 路径，并用统一骨干和训练配置对照单通道原始编码与三通道独热编码。当前可变形模型的三通道入口会先恢复为单通道。
- 使用至少三个配对种子报告均值与标准差，补齐按缺陷数量分组的完全匹配率、正常晶圆误报率、独立推理脚本和最终报告。
