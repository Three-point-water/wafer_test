# MixedWM38 晶圆缺陷识别项目交接文档

核对日期 2026-12-04

项目使用 PyTorch 对 MixedWM38 晶圆图做多标签分类，预测 C2 到 C9 的 8 类基本缺陷。[项目仓库](https://github.com/Three-point-water/wafer_test) · [数据集说明](reference/WaferMap/README.md)

## 接手速览

- **已有产物**。本地有清洗后的数据、固定切分、近重复筛查报告，以及 BaselineCNN 和 WaferDeformableCNN 的最佳检查点。有 `data/wafer_tensors.pt` 就可以直接训练或复算指标。 [产物字段](#当前数据产物) · [实测结果](#已保存的模型结果)
- **从哪里运行**。根目录包含预处理和单通道、三通道独热的三种子训练入口。`others/` 提供单种子训练、基线训练、分步处理、数据审计和复核图。 [脚本索引](#python-文件说明) · [运行命令](#运行与复现)
- **实验进度**。两个正式检查点都已用当前测试集复算。早停入口已验证触发和最佳权重恢复，全量早停实验待跑。当前切分保留已发现的跨集近重复候选。 [待完成的实验](#待完成的实验)

## 数据处理与复核

- 原始数据包含 **38,015** 张 `52×52` 晶圆图。像素值 `0`、`1`、`2` 分别表示空白、测试通过、测试失效。标签按 C2 到 C9 排列，每条是 8 位二值向量，全零代表正常，多个 `1` 代表混合缺陷。数据共有 38 种标签组合。[原始数据](reference/archive/Wafer_Map_Datasets.npz) · [标签与索引说明](reference/archive/Description.pdf)
- 原始审计发现 105 张图含像素值 `3`，共 214 个异常像素。完全重复图有 1,023 组，其中 319 组会跨过原仓库的完整 80/20 切分。清洗先剔除这 105 条异常样本，再从剩余样本中移除 1,020 条完全重复项，每组保留原始行号最小的一条。[原始审计](others/audit_wafer_npz.py) · [清洗](others/clean_wafer_npz.py)
- 清洗后保留 **36,890** 条样本及全部 38 种标签组合。用固定种子 `10` 按完整的 8 位标签组合做 80/10/10 分层，训练、验证、测试分别有 **29,512 / 3,689 / 3,689** 条，三个集合均覆盖 38 种组合。复审中异常像素、文档标签不一致、跨集索引重叠及跨集完全重复图均为 0，包含旋转或镜像后完全相同的情况。[切分脚本](preprocess_wafer_dataset.py) · [清洗后审计](others/inspect_cleaned_wafer_npz.py)
- 近重复筛查允许每轴平移最多 1 像素，要求有效晶粒并集上的差异率不超过 2%，失效区域交并比至少为 85%。当前切分有 **6 对**候选，训练／验证 3 对、训练／测试 2 对、验证／测试 1 对。对照图显示每对相差 1 至 38 个晶粒，符合轻微扰动特征。当前实验保留了这些样本，样本来源仍待确认。[筛查报告](data/near_duplicates.json) · [对照图示例](data/near_duplicate_review/pair_04_train_test_34873_34870.png)

8 个标签列依次是 C2 中心缺陷、C3 环形缺陷、C4 边缘局部缺陷、C5 边缘环形缺陷、C6 局部缺陷、C7 近全片缺陷、C8 划痕和 C9 随机缺陷。 [标签常量](preprocess_wafer_dataset.py)

## Python 文件说明

### 根目录脚本

项目根目录包含一键预处理和两种输入编码的三种子训练入口。

| 文件 | 用途与输入输出 |
| --- | --- |
| [preprocess_wafer_dataset.py](preprocess_wafer_dataset.py) | 一键检查、审计和清洗原始数据，再编码 Tensor 并生成 80/10/10 分层切分。近重复筛查和清洗后复审通过辅助脚本单独执行。 |
| [train_wafer_deformable_cnn_multi_seed.py](train_wafer_deformable_cnn_multi_seed.py) | 将独热 Tensor 恢复为单通道 `0/1/2` 像素值，在固定切分上用三个种子训练并汇总测试指标。 |
| [train_wafer_deformable_cnn_multi_seed_one_hot.py](train_wafer_deformable_cnn_multi_seed_one_hot.py) | 将三通道独热 Tensor 直接送入首层，复用单通道入口的训练与评估流程。 |

### `others/` 辅助脚本

此目录中的脚本可单独运行，用于分步预处理、清洗后复审、近重复筛查与可视化，以及基线训练和可变形 CNN 的早停训练。

| 文件 | 用途与输入输出 |
| --- | --- |
| [others/inspect_wafer_npz.py](others/inspect_wafer_npz.py) | 快速查看原始 `.npz` 的字段、形状、像素频数和标签分布。`--index` 指定要预览的样本。也提供辅助脚本共用的缺陷名称。 |
| [others/audit_wafer_npz.py](others/audit_wafer_npz.py) | 检查异常像素、标签、完全重复图及旋转或镜像匹配。可审计参考代码切分或通过 `--split-indices` 指定实际切分，提供清洗和复审共用的加载与检查函数。 |
| [others/clean_wafer_npz.py](others/clean_wafer_npz.py) | 从原始数据剔除含值 `3` 的图并去重，输出 `data/Wafer_Map_Datasets_cleaned.npz`。遇到未知像素值、无效标签或重复图标签冲突时停止导出。 |
| [others/prepare_wafer_tensors.py](others/prepare_wafer_tensors.py) | 将清洗后的图像编码为三通道 Tensor，按完整标签组合分层，输出 `data/wafer_tensors.pt` 和 `data/splits.npz`。 |
| [others/screen_wafer_near_duplicates.py](others/screen_wafer_near_duplicates.py) | 读取清洗数据和切分索引，按差异率、失效区域交并比和平移范围筛查跨集近重复，输出 `data/near_duplicates.json`。 |
| [others/inspect_cleaned_wafer_npz.py](others/inspect_cleaned_wafer_npz.py) | 打印清洗后数据结构、8 类缺陷和 38 种组合的样本数，通过原始行号核对标签。传入 `--split-indices` 后检查实际切分的跨集重复。 |
| [others/review_wafer_near_duplicates.py](others/review_wafer_near_duplicates.py) | 读取筛查报告，逐对复算指标并打印原始索引、清洗后索引和变化类型。在 `data/near_duplicate_review/` 生成参考图、对齐图和差异图组成的 PNG。 |
| [others/train_baseline_cnn.py](others/train_baseline_cnn.py) | 用两层 `Conv2d → BatchNorm → ReLU`、一次最大池化、全局平均池化和线性层实现 BaselineCNN，复用共用训练流程。默认输出 `data/baseline_cnn.pt`。 |
| [others/train_wafer_deformable_cnn.py](others/train_wafer_deformable_cnn.py) | 单种子训练入口，复刻 WaferMap 的五层模型。每个块先做逐通道双线性重采样，再做 `3×3` 卷积、BatchNorm 和 ReLU。该脚本提供基线和单种子辅助入口共用的训练函数，默认输出 `data/wafer_deformable_cnn.pt`。 |
| [others/train_wafer_deformable_cnn_early_stopping.py](others/train_wafer_deformable_cnn_early_stopping.py) | 复用可变形模型及其优化器，向共用训练循环传入 `--patience` 和 `--min-delta`。默认保存到 `data/wafer_deformable_cnn_early_stopping.pt`。 |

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
| [near_duplicates.json](data/near_duplicates.json) 和 `data/near_duplicate_review/` | 保存候选的原始行号、清洗后行号、差异率、IoU、平移量及 6 张复核图。 |
| [baseline_cnn.pt](data/baseline_cnn.pt) 与 [wafer_deformable_cnn.pt](data/wafer_deformable_cnn.pt) | 保存最佳模型权重、选中轮次、训练与验证历史、测试指标和该次运行配置。 |

三通道编码按空白、通过、失效排列，训练前转为 `float32`。切分索引使用从 0 开始的清洗后行号，通过 `original_indices` 转换成原始行号。训练读 `wafer_tensors.pt` 内的 `splits`，清洗后审计和近重复筛查读 `splits.npz`。重做切分后要使用同一次生成的两份文件。向**原始**审计传入 `--split-indices` 时应使用原始行号。

## 训练入口的默认配置

| 入口 | `--epochs` | `--batch-size` | 优化器与初始学习率 | 停止条件 |
| --- | ---: | ---: | --- | --- |
| BaselineCNN | 40 | 128 | Adam，`0.001` | 完成指定轮数 |
| WaferDeformableCNN | 80 | 32 | Nesterov SGD，`0.0001` | 完成指定轮数 |
| WaferDeformableCNN 早停版 | 80（上限） | 32 | Nesterov SGD，`0.0001` | 验证宏平均 F1 或轮数上限 |

各训练入口默认使用种子 `10`，独立于预处理的切分种子。可变形模型默认动量为 `0.9`，每个更新步按 `lr / (1 + 1e-6 × step)` 衰减。早停默认 `--patience 10 --min-delta 0.0001`。相对上一次达到改善要求的 F1，增幅超过 `min_delta` 时重置计数，连续 `patience` 轮达不到要求时停止。早停检查点额外保存 `early_stopping` 字段，记录监控指标、参数、实际轮数和触发状态。

## 已保存的模型结果

各入口都输出 8 维 logits，使用 `BCEWithLogitsLoss`，以固定概率阈值 `0.5` 计算预测。检查点选择按验证集宏平均 F1 排序，并列时取验证损失更低的一轮。训练结束后恢复最佳权重，再对测试集评估。下表取自当前两份正式检查点，并用现有测试集重载复算。

| 检查点记录 | BaselineCNN | WaferDeformableCNN |
| --- | ---: | ---: |
| 训练轮数／最佳轮次 | 40／40 | 50／50 |
| 批大小 | 128 | 32 |
| 优化器／初始学习率 | Adam／0.001 | Nesterov SGD／0.0001 |
| 最佳验证宏平均 F1 | 0.7935 | 0.9123 |
| 测试 BCE 损失 | 0.2328 | 0.0849 |
| 测试宏平均 F1 | 0.7920 | 0.9468 |
| 测试 8 位标签完全匹配率 | 36.49% | 88.15% |
| C4 边缘局部缺陷测试召回率 | 0.00% | 90.83% |
| C7 近全片缺陷测试召回率 | 100.00% | 64.29% |

两次训练均用种子 `10`。C4 和 C7 在测试集分别有 1,200 和 14 条正例。表中结果对应当前含近重复候选的切分及各自的训练配置。读取检查点时可用 `torch.load(..., map_location="cpu", weights_only=True)`，再用对应模型类加载 `model_state_dict`。同一检查点中的 `history`、`best_epoch`、`test` 和 `config` 可用于复现该次运行。 [基线检查点](data/baseline_cnn.pt) · [可变形模型检查点](data/wafer_deformable_cnn.pt)

## 路径和运行环境

- 已验证环境为 Windows、Python `3.10.21`、NumPy `2.2.6`、PyTorch `2.14.0+cu126`、Pillow `12.3.0`，训练使用 RTX 2050。下文的 `python` 指已安装这些依赖的解释器，本机可用 `E:\app\anaconda3\envs\test\python.exe`。无 GPU 时可传 `--device cpu`。近重复筛查要求 NumPy 2.0 或更高版本，PNG 复核默认用微软雅黑，可通过 `--font` 更换字体。
- `data/`、`reference/archive/`、`reference/WaferMap/` 和 `proposal/` 是 Git 忽略的本地目录。新克隆后从数据源取得 `Wafer_Map_Datasets.npz`，放入 `reference/archive/` 即可生成训练数据。需要核对原始实现时可另外取得上游 WaferMap 仓库。 [Git 忽略规则](.gitignore) · [数据源与准备步骤](README.md)
- 默认路径根据脚本所在位置确定，整目录搬迁时保留 `others/`、`data/` 和 `reference/` 的相对布局。显式传入的相对路径从终端当前目录或 IDE 的工作目录解析。`near_duplicates.json` 记录生成时的数据集绝对路径，复用旧报告可传 `--dataset` 指定新位置。检查点的 `config.tensors` 记录训练当时的数据路径，入口实际使用当前 `--tensors` 或默认值。

## 运行与复现

以下命令从项目根目录运行。已有清洗数据和切分时，可以先从第二行的只读审计开始。第一行重新生成默认数据产物，做新切分实验时可用 `--output-dir data/experiment` 另存。

```powershell
python preprocess_wafer_dataset.py --seed 10
python others/inspect_cleaned_wafer_npz.py --split-indices data/splits.npz
python others/screen_wafer_near_duplicates.py
python others/review_wafer_near_duplicates.py --dataset data/Wafer_Map_Datasets_cleaned.npz
```

如需分步运行预处理，可依次执行以下四条命令。

```powershell
python others/inspect_wafer_npz.py
python others/audit_wafer_npz.py
python others/clean_wafer_npz.py
python others/prepare_wafer_tensors.py --seed 10
```

前两条训练命令复现当前检查点配置，另存为带 `_repro` 后缀的文件。第三条用于新的早停实验。使用其他目录的数据时，通过 `--tensors` 指向该次预处理生成的 `wafer_tensors.pt`。

```powershell
python others/train_baseline_cnn.py --epochs 40 --batch-size 128 --learning-rate 0.001 --seed 10 --checkpoint data/baseline_cnn_repro.pt
python others/train_wafer_deformable_cnn.py --epochs 50 --batch-size 32 --learning-rate 0.0001 --momentum 0.9 --lr-decay 1e-6 --seed 10 --checkpoint data/wafer_deformable_cnn_repro.pt
python others/train_wafer_deformable_cnn_early_stopping.py --epochs 80 --patience 10 --min-delta 0.0001
```

用相同的种子和固定切分运行单通道与三通道独热对照。

```powershell
python train_wafer_deformable_cnn_multi_seed.py --seeds 10 20 30
python train_wafer_deformable_cnn_multi_seed_one_hot.py --seeds 10 20 30
```

## 本次核对记录

核对了 14 个 Python 文件，其中 3 个上游脚本按参考源码检查。全量预处理在临时目录重建了与现有数据一致的清洗文件、Tensor 和切分索引，复查也复现了 6 对近重复候选并生成了复核图。三个训练入口在同一份小样本上通过 CUDA 验证，早停版生成了含 `early_stopping` 字段的检查点。

## 待完成的实验

- 核对 6 对近重复候选的来源记录。确认有关联后按组分配到同一个子集，重新分层和审计，再在新切分上评估。现有原始索引可用于定位记录。
- 在固定切分上运行完整早停实验，记录实际训练轮数、最佳轮次和测试指标。当前早停证据来自小样本训练，两个正式检查点来自固定轮数入口。
- 实现提案中的 `torchvision.ops.DeformConv2d` 路径，并用统一骨干和训练配置对照单通道原始编码与三通道独热编码。根目录的两个三种子入口使用 WaferMap 的逐通道重采样，已支持两种编码。
- 使用至少三个配对种子报告均值与标准差，补齐按缺陷数量分组的完全匹配率、正常晶圆误报率、独立推理脚本和最终报告。
