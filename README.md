# MixedWM38 晶圆缺陷识别

本项目使用 PyTorch 对 `52×52` 晶圆图做多标签分类，预测 C2 到 C9 的 8 类基本缺陷。每张图可以同时含有多类缺陷，8 个标签全为零表示正常晶圆。

## 研究问题与进度

| 新版提案 | 当前状态 |
| --- | --- |
| **RQ1 输入编码**。比较单通道 `0/1/2` 原始编码与三通道独热编码。 | 两种三种子训练入口已就绪，共用数据切分和训练流程。全量对照结果待产出。 |
| **RQ2 缺陷共存**。按每张图的真实缺陷类型数分组，报告各类召回率和正例数，并统计正常晶圆误报。 | 分析脚本已实现，支持两种输入编码的三种子检查点，可生成表格、JSON 和图表。本地尚无完整的三种子训练产物，正式分析结果待生成。 |
| **RQ3 低标注学习**。在 `5%`、`10%`、`25%` 标注比例下对比从头训练和自监督预训练后微调。 | 有效晶粒掩码预训练、低标注子集及同一单通道 DCN 的全标注参考实验待完成。 |

当前原型使用 WaferMap 的逐通道双线性重采样加普通卷积。提案中的 `torchvision.ops.DeformConv2d` 路径待实现。清洗后有 **36,890** 张晶圆图，固定的训练、验证、测试集分别有 **29,512 / 3,689 / 3,689** 张。当前切分保留 **6 对跨集近重复候选**，归组后重切分仍待完成。 [本地新版提案](<proposal/Project Proposal.pdf>) · [交接文档](<handover document.md>)

## 准备数据

将 MixedWM38 的 `Wafer_Map_Datasets.npz` 解压至 `reference/archive/Wafer_Map_Datasets.npz`。原始文件包含 `arr_0` 晶圆图和 `arr_1` 标签。从项目根目录在装有 NumPy 和 PyTorch 的 Python 环境运行预处理。已有 `data/wafer_tensors.pt` 时可直接训练。 [数据来源](https://github.com/Junliangwangdhu/WaferMap)

```powershell
python preprocess_wafer_dataset.py --seed 10
```

预处理生成清洗后的 NPZ、训练 Tensor 和切分索引。预处理种子 `10` 固定按完整标签向量分层后的样本划分和顺序。单通道入口将独热数据还原为 `0/1/2`，三通道入口直接使用空白、通过、失效三个通道。两者使用同一份训练、验证和测试切分。

## 运行三种子编码对照

```powershell
python train_wafer_deformable_cnn_multi_seed.py --seeds 10 20 30
python train_wafer_deformable_cnn_multi_seed_one_hot.py --seeds 10 20 30
```

两个入口默认用 `10`、`20`、`30` 各训练一次，每组种子控制模型初始化和训练样本打乱。每组最多 **200 轮**，批大小 **32**，初始学习率 **0.0003**。训练前打印设备、种子、各集合样本数、初始学习率和早停设置。早停监控验证宏平均 F1，连续未改善轮数上限为 `10`，最小改善量为 `0.0001`。`--device auto` 优先使用 CUDA，也可指定 `--device cpu`。

每次运行在各自的默认输出目录 `data/wafer_deformable_cnn_multi_seed/` 或 `data/wafer_deformable_cnn_multi_seed_one_hot/` 下新建 `run_*` 子目录。每个种子的最佳检查点按验证宏平均 F1 选择，F1 相同时选验证损失更低的一轮。训练汇总 `summary.json` 包含逐种子结果及测试指标均值，提案要求的整体指标跨种子标准差待补齐。

## 运行 RQ2 缺陷共存分析

从项目根目录运行。两个入口各自选择对应训练目录中 `summary.json` 最近生成或更新的运行。需要分析指定的训练时，可用 `--run-dir` 指向包含三份检查点的 `run_*` 目录。 [单通道分析入口](analyse_wafer_rq2.py) · [三通道独热分析入口](analyse_wafer_rq2_one_hot.py)

```powershell
python analyse_wafer_rq2.py
python analyse_wafer_rq2_one_hot.py
```

每次分析读取同一训练运行的三个最佳检查点，在原测试集上用 `0.5` 阈值逐种子推理。如果 Tensor 文件已迁移，用 `--tensors data/wafer_tensors.pt` 指向该次训练使用的同一份文件。脚本按真实缺陷类型数 `K` 分组，汇总逐类召回率、正例数及三种子的样本标准差。零正例的单元格显示 `N/A`。对 `K=0` 的正常晶圆，预测出至少一种缺陷即计为误报。

单通道和三通道结果分别直接写入 `analyse/single_channel/` 和 `analyse/three_channel_one_hot/`，每次成功运行都会覆盖对应目录中的同名结果。`rq2_report.md` 包含召回率对照、相对单缺陷组的百分点变化、逐种子明细和正常晶圆误报表。`rq2_summary.json` 保存计数和指标。安装可选依赖 `matplotlib` 后，还会生成召回率折线图 `rq2_recall_trends.png` 和热力图 `rq2_recall_heatmap.png`。

## 复核数据

```powershell
python others/inspect_cleaned_wafer_npz.py --split-indices data/splits.npz
python others/screen_wafer_near_duplicates.py
python others/review_wafer_near_duplicates.py --dataset data/Wafer_Map_Datasets_cleaned.npz
```

近重复筛查需要 NumPy 2.0 或更高版本。复核图使用 Pillow，默认字体为微软雅黑，可通过 `--font` 指定本机中文字体。`data/`、`analyse/`、`reference/archive/`、`reference/WaferMap/` 和 `proposal/` 为 Git 忽略的本地目录。单种子入口、历史检查点和复现命令见交接文档。 [项目交接文档](<handover document.md>)
