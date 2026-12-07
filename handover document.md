# MixedWM38 晶圆缺陷识别项目交接文档

核对日期 2026-12-07，源码基线 `377ccca`

项目使用 PyTorch 对 MixedWM38 晶圆图做多标签分类，预测 C2 到 C9 的 8 类基本缺陷。本地已有清洗数据、固定切分、近重复筛查报告和两份历史单次训练检查点。根目录提供单通道与三通道独热的三种子训练入口。 [本地新版提案](<proposal/Project Proposal.pdf>) · [项目仓库](https://github.com/Three-point-water/wafer_test) · [数据集说明](reference/WaferMap/README.md)

## 研究问题与当前进度

### RQ1 输入编码

两个根目录入口在同一份 Tensor 和固定切分上，以默认种子 `10`、`20`、`30` 分别训练。它们共用首层之后的网络结构、优化器、早停、检查点选择和测试评估。单通道模型还原 `0/1/2` 像素值，三通道模型直接读取空白、通过、失效三个独热通道并调整首层输入。 [单通道三种子入口](train_wafer_deformable_cnn_multi_seed.py) · [三通道独热入口](train_wafer_deformable_cnn_multi_seed_one_hot.py)

当前原型复刻 WaferMap 的五个卷积块。每块先预测偏移并逐通道双线性重采样，再执行 `3×3` 卷积、BatchNorm 和 ReLU。输出通道依次为 `32、64、128、256、128`，随后用全局平均池化和线性层输出 8 维 logits。提案指定的 `torchvision.ops.DeformConv2d` 路径及其配套偏移预测分支待实现。双编码全量配对指标待汇总，本地已有的是下文记录的两份单次训练检查点。

### RQ2 缺陷共存

提案要求按测试图的**真实缺陷类型数**分组，报告每组内每一缺陷类别的召回率和正例数，并统计正常晶圆的误报。现有 `evaluate` 输出整个测试集的逐类召回率、F1 和正例数，以及总体宏平均 F1 和 8 位标签完全匹配率。分组指标和正常晶圆误报统计待实现。 [当前评估](train_wafer_deformable_cnn_multi_seed.py)

### RQ3 低标注自监督预训练

提案的预训练使用全部训练集晶圆图，掩去有效晶粒并预测其通过或失效状态。随后分别在 `5%`、`10%`、`25%` 训练标注比例下，用**同一批有标签训练样本**对比同一个单通道 DCN 从头训练和从预训练权重微调。`100%` 训练标注下从头训练的同架构单通道 DCN 作为参考，验证集标签单独计数。报告需给出各比例上相对于从头训练的差值，以及距全标注参考的差距。

标注子集、掩码预训练、权重迁移、少标签微调和对应的全标注参考实验均待实现。已有的 BaselineCNN 检查点来自两层普通 CNN，作为现有原型结果保留。

### 共同的评估要求

用概率阈值 `0.5` 计算验证宏平均 F1 并进行早停。固定设置后，以同一阈值在留出的测试集上完成受控比较。提案要求用至少三组配对种子报告宏平均 F1 和完全匹配率的均值及标准差。当前三种子入口支持保存逐种子指标和均值，标准差待补齐。

用于独立推理的阈值将在验证集选定。最终交付仍包括可复现的运行配置、权重、实验报告和能对原始晶圆图输出 8 个分数及预测标签的推理脚本。

## 数据处理与复核

- 原始数据有 **38,015** 张 `52×52` 晶圆图和 38 种标签组合。像素值 `0`、`1`、`2` 分别表示空白、测试通过、测试失效。标签按 C2 到 C9 排列，每条是 8 位二值向量。 [原始数据](reference/archive/Wafer_Map_Datasets.npz) · [标签与索引说明](reference/archive/Description.pdf)
- 原始审计找到 105 张含像素值 `3` 的图，共 214 个异常像素。完全重复图有 1,023 组，其中 319 组会跨过上游原始的完整 80/20 切分。清洗剔除 105 张异常图，再从剩余数据中移除 1,020 张完全重复图，每组保留原始行号最小的一条。 [原始审计](others/audit_wafer_npz.py) · [清洗](others/clean_wafer_npz.py)
- 清洗后保留 **36,890** 张图和全部 38 种标签组合。种子 `10` 按完整标签向量做 80/10/10 分层，训练、验证、测试集分别有 **29,512 / 3,689 / 3,689** 张，各覆盖 38 种组合。清洗后异常像素、文档标签不一致、跨集索引重叠和跨集完全重复均为 0，包含旋转或镜像后的完全匹配。当前测试集有 100 张正常图。 [切分与预处理](preprocess_wafer_dataset.py) · [清洗后审计](others/inspect_cleaned_wafer_npz.py)
- 近重复筛查允许每轴最多平移 1 像素，要求有效晶粒并集上的差异率不超过 2%，失效区域 IoU 至少为 85%。当前切分有 **6 对**候选，训练／验证 3 对、训练／测试 2 对、验证／测试 1 对。对齐后每对相差 1 至 38 个晶粒。候选仍在当前切分中，来源待确认，正式实验还需按相关样本组重切分并复核标签覆盖和跨集近重复。 [筛查报告](data/near_duplicates.json) · [对照图示例](data/near_duplicate_review/pair_04_train_test_34873_34870.png)

8 个标签依次是 C2 中心缺陷、C3 环形缺陷、C4 边缘局部缺陷、C5 边缘环形缺陷、C6 局部缺陷、C7 近全片缺陷、C8 划痕和 C9 随机缺陷。 [标签常量](preprocess_wafer_dataset.py)

## Python 文件说明

### 根目录脚本

| 文件 | 用途与输入输出 |
| --- | --- |
| [preprocess_wafer_dataset.py](preprocess_wafer_dataset.py) | 一键检查、审计和清洗原始数据，再编码 Tensor 并生成 80/10/10 分层切分。 |
| [train_wafer_deformable_cnn_multi_seed.py](train_wafer_deformable_cnn_multi_seed.py) | 定义可变形模型和两种编码共用的训练流程。直接运行时用单通道输入，保存逐种子检查点并汇总测试指标。 |
| [train_wafer_deformable_cnn_multi_seed_one_hot.py](train_wafer_deformable_cnn_multi_seed_one_hot.py) | 调用共用训练流程，将三通道独热 Tensor 直接送入首层并使用独立输出目录。 |

### `others/` 辅助脚本

| 文件 | 用途与输入输出 |
| --- | --- |
| [others/inspect_wafer_npz.py](others/inspect_wafer_npz.py) | 查看原始 NPZ 字段、形状、像素频数和标签分布。`--index` 指定预览样本。 |
| [others/audit_wafer_npz.py](others/audit_wafer_npz.py) | 检查异常像素、标签、完全重复图及旋转或镜像匹配。可审计上游参考切分或通过 `--split-indices` 指定实际切分。 |
| [others/clean_wafer_npz.py](others/clean_wafer_npz.py) | 剔除含值 `3` 的图并去重，输出 `data/Wafer_Map_Datasets_cleaned.npz`。遇到未知像素、无效标签或重复图标签冲突时停止。 |
| [others/prepare_wafer_tensors.py](others/prepare_wafer_tensors.py) | 对清洗后的图像做三通道编码和分层切分，生成 `data/wafer_tensors.pt` 与 `data/splits.npz`。 |
| [others/inspect_cleaned_wafer_npz.py](others/inspect_cleaned_wafer_npz.py) | 复查数据结构、缺陷分布及原始行号对应的标签。传入 `--split-indices` 后检查实际切分的跨集完全重复。 |
| [others/screen_wafer_near_duplicates.py](others/screen_wafer_near_duplicates.py) | 根据像素差异率、失效区域 IoU 和平移范围筛查跨集近重复，输出 `data/near_duplicates.json`。 |
| [others/review_wafer_near_duplicates.py](others/review_wafer_near_duplicates.py) | 读取筛查报告，逐对复算并在 `data/near_duplicate_review/` 生成参考、对齐和差异图。 |
| [others/train_baseline_cnn.py](others/train_baseline_cnn.py) | 两层普通 CNN，直接使用三通道独热输入。默认输出 `data/baseline_cnn.pt`。 |
| [others/train_wafer_deformable_cnn.py](others/train_wafer_deformable_cnn.py) | 单通道单种子入口，默认使用验证宏平均 F1 早停。提供基线和单种子辅助入口共用的训练函数，默认输出 `data/wafer_deformable_cnn.pt`。 |
| [others/train_wafer_deformable_cnn_early_stopping.py](others/train_wafer_deformable_cnn_early_stopping.py) | 复用单种子 F1 早停流程，默认另存 `data/wafer_deformable_cnn_early_stopping.pt`。 |
| [others/train_wafer_deformable_cnn_val_loss.py](others/train_wafer_deformable_cnn_val_loss.py) | 以验证损失判断早停，最佳权重仍按验证宏平均 F1 选择。默认另存 `data/wafer_deformable_cnn_val_loss.pt`。 |

### WaferMap 上游参考脚本

| 文件 | 用途 |
| --- | --- |
| [trian_mutil_label.py](reference/WaferMap/trian_mutil_label.py) | Keras/TensorFlow 五层网络、训练配置和完全匹配指标。原版先做 80/20 切分，再各取前 1,000 条用于训练和验证。 |
| [layers_train.py](reference/WaferMap/layers_train.py) | 定义 `ConvOffset2D_train`，预测偏移、重排通道并调用双线性采样。 |
| [deform_conv.py](reference/WaferMap/deform_conv.py) | 实现偏移网格、坐标裁剪和双线性插值，包含 TensorFlow 与 NumPy/SciPy 参考函数。 |

## 数据与运行产物

| 产物 | 内容 |
| --- | --- |
| [Wafer_Map_Datasets_cleaned.npz](data/Wafer_Map_Datasets_cleaned.npz) | `arr_0` 为 `int32` 图像 `(36890, 52, 52)`，`arr_1` 为 `int32` 标签 `(36890, 8)`。`original_indices` 记录原始行号。 |
| [wafer_tensors.pt](data/wafer_tensors.pt) | `images` 为 `uint8` 三通道图像 `(36890, 3, 52, 52)`，`labels` 为 `float32` 标签 `(36890, 8)`，还包含 `original_indices`、`splits` 和 `seed`。 |
| [splits.npz](data/splits.npz) | `train`、`val`、`test` 三组切分索引，用于数据复审和近重复筛查。 |
| [near_duplicates.json](data/near_duplicates.json) 和 `data/near_duplicate_review/` | 记录候选对的原始行号、清洗后行号、差异率、IoU、平移量，并保存 6 张复核图。 |
| [baseline_cnn.pt](data/baseline_cnn.pt) 与 [wafer_deformable_cnn.pt](data/wafer_deformable_cnn.pt) | 本地已有的两份历史单次检查点，包含最佳权重、轮次、训练与验证历史、测试指标和运行配置。 |
| `data/wafer_deformable_cnn_multi_seed/run_*` 与 `data/wafer_deformable_cnn_multi_seed_one_hot/run_*` | 三种子入口创建的独立运行目录，完成后各含三个 `seed_<种子>.pt` 和一个 `summary.json`。 |

训练读取 `wafer_tensors.pt` 内的切分，清洗后复审和近重复筛查读取 `splits.npz`，两份索引已核对一致。索引使用从 0 开始的清洗后行号，`original_indices` 将其映射回原始数据。向原始审计传入 `--split-indices` 时应使用原始行号。重做切分后配套使用同一次生成的两份文件。

三种子检查点在 `config.input_channels` 标明输入通道数。`summary.json` 中的 `runs` 保存每组的最佳轮次、早停信息、测试指标及相对检查点路径，`mean_test` 记录测试损失、宏平均 F1、完全匹配率及各类 F1 和召回率的均值。各组使用相同的测试集，`support` 来自该测试集的正例计数。

## 训练入口的默认配置

| 入口 | 模型输入 | 训练种子 | 轮数上限 | 批大小 | 优化器与初始学习率 | 停止条件 |
| --- | --- | --- | ---: | ---: | --- | --- |
| BaselineCNN | 三通道独热 | 10 | 40 | 128 | Adam，`0.001` | 完成指定轮数 |
| 单种子可变形模型及 F1 早停入口 | 单通道 | 10 | 200 | 32 | Nesterov SGD，`0.0003` | 验证宏平均 F1 早停或轮数上限 |
| 单种子 Val loss 入口 | 单通道 | 10 | 200 | 32 | Nesterov SGD，`0.0003` | 验证损失早停或轮数上限 |
| 两个三种子入口 | 单通道或三通道独热 | 10、20、30 | 每组 200 | 32 | Nesterov SGD，`0.0003` | 验证宏平均 F1 早停或轮数上限 |

训练种子控制模型初始化和训练样本打乱，预处理的切分种子单独设定。可变形模型默认动量为 `0.9`，学习率按 `初始学习率 / (1 + 1e-6 × step)` 随参数更新步数衰减。

各入口输出 8 维 logits，使用 `BCEWithLogitsLoss`，评估时等价于以 `0.5` 为 Sigmoid 概率阈值。最佳权重按验证宏平均 F1 选择，并列时取验证损失更低的一轮。训练结束后恢复最佳权重，再评估测试集。

早停默认 `--patience 10 --min-delta 0.0001`。参考值取最近一次达到改善要求的指标值。验证宏平均 F1 上升超过 `min_delta` 时重置计数，Val loss 入口用验证损失下降超过 `min_delta` 重置计数。三种子入口启动时打印连续未改善轮数上限。早停检查点中的 `early_stopping` 保存指标名、参数、实际轮数及触发状态。

## 已保存的模型结果

下表为现有两份固定轮数检查点记录的指标。两次均用种子 `10`，作为当前切分上的单次原型结果。

| 检查点记录 | BaselineCNN | 单通道 WaferDeformableCNN |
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

C4 和 C7 在测试集分别有 1,200 和 14 条正例。读取检查点可用 `torch.load(..., map_location="cpu", weights_only=True)`，再创建对应模型并加载 `model_state_dict`。读取三种子权重时，通过保存的 `config.input_channels` 实例化相应的模型输入。 [基线检查点](data/baseline_cnn.pt) · [单通道可变形检查点](data/wafer_deformable_cnn.pt)

## 路径和运行环境

- 历史训练环境为 Windows、Python `3.10.21`、NumPy `2.2.6`、PyTorch `2.14.0+cu126` 和 Pillow `12.3.0`，设备为 RTX 2050。`--device auto` 优先使用 CUDA，也可指定 `--device cpu`。
- 近重复筛查使用 NumPy 2.0 或更高版本。复核图使用 Pillow，默认微软雅黑，可以通过 `--font` 指定本机支持中文的字体。复用旧 `near_duplicates.json` 时用 `--dataset` 指向本机数据文件，因为报告记录生成时的绝对路径。
- `data/`、`reference/archive/`、`reference/WaferMap/` 和 `proposal/` 是 Git 忽略的本地目录。新克隆后将下载的原始 NPZ 放入 `reference/archive/`。默认数据和输出路径相对项目目录解析，显式相对路径按终端当前目录解析。 [Git 忽略规则](.gitignore) · [数据准备](README.md#准备数据)

## 运行与复现

以下命令从项目根目录运行。已有清洗数据和 Tensor 时可直接读入。重新生成默认数据用第一条命令，实验性切分可以用 `--output-dir data/experiment` 另存。

```powershell
python preprocess_wafer_dataset.py --seed 10
python others/inspect_cleaned_wafer_npz.py --split-indices data/splits.npz
python others/screen_wafer_near_duplicates.py
python others/review_wafer_near_duplicates.py --dataset data/Wafer_Map_Datasets_cleaned.npz
```

分步预处理可依次运行。

```powershell
python others/inspect_wafer_npz.py
python others/audit_wafer_npz.py
python others/clean_wafer_npz.py
python others/prepare_wafer_tensors.py --seed 10
```

运行原型编码对照时，两条命令使用同一份 Tensor 和同一组种子。如需更换数据，用 `--tensors` 指向同一个 Tensor 文件。其他训练参数也应成对保持相同。

```powershell
python train_wafer_deformable_cnn_multi_seed.py --seeds 10 20 30
python train_wafer_deformable_cnn_multi_seed_one_hot.py --seeds 10 20 30
```

按历史配置复跑旧结果时，显式使用对应的轮数和学习率，并另存检查点。可变形入口设置 `--patience 50` 以跑满 50 轮。

```powershell
python others/train_baseline_cnn.py --epochs 40 --batch-size 128 --learning-rate 0.001 --seed 10 --checkpoint data/baseline_cnn_repro.pt
python others/train_wafer_deformable_cnn.py --epochs 50 --batch-size 32 --learning-rate 0.0001 --momentum 0.9 --lr-decay 1e-6 --seed 10 --patience 50 --checkpoint data/wafer_deformable_cnn_repro.pt
```

## 本次核对记录

核对并通过语法检查的源码共 17 个 Python 文件，其中 14 个为项目脚本，3 个为上游参考。复跑了原始与清洗后数据审计、近重复筛查及复核图生成，复现了 6 对候选。逐批核对了 Tensor 中的像素、标签、原始行号和切分索引。当前 macOS 环境缺少 PyTorch，六个训练入口及默认参数使用模拟依赖验证，模型指标从已有检查点读取。
