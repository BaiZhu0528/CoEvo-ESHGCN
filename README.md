# CoEvo-MCGCN

**Co-Evolutionary Multi-Channel Graph Convolutional Network for Traffic Forecasting**

CoEvo-MCGCN 是面向城市道路速度预测的协同演化多通道图卷积网络。模型基于宏观区域与微观道路的双层图结构，结合先验引导的正交初始化、宏微交互、拓扑扰动、权重剪枝与知识蒸馏，以兼顾预测精度与边缘部署需求。

本仓库仅提供最终模型及其完整训练、学生微调与评估流程，不包含中间实验版本。支持三种推理输出：**Teacher（稠密教师）**、**Student（稀疏学生）** 和 **Ensemble（集成预测）**。

## 1. 环境依赖

- Python 3.10–3.12
- PyTorch 2.5.1（推荐 CUDA 12.1；原实验使用 NVIDIA A100）
- NumPy、SciPy、Matplotlib

以 CUDA 12.1 环境为例：

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

CPU 环境可将上方 PyTorch 安装源替换为 `https://download.pytorch.org/whl/cpu`。可选计算量分析依赖：`pip install -r requirements-optional.txt`。

```bash
python run.py self-check
```

该命令验证训练损失、梯度、调度器、早停及掩码指标，不需要数据或模型权重，不等同于完整数据集复现。

## 2. 数据集

| 数据集 | 数据类型 | 道路节点 | 区域节点 | 输入/预测长度 |
| --- | --- | ---: | ---: | --- |
| JiNan_City | 道路速度 | 561 | 20 | 12 / 12 |
| XiAn_City | 道路速度 | 792 | 40 | 12 / 12 |

原始数据和预处理数据受数据提供方的使用条件约束，仓库不附带数据、真实值、模型权重或实验预测文件。请通过获授权的渠道取得相应数据，并按以下目录组织：

```text
data/
├── JiNan_City/
│   ├── train.npz, val.npz, test.npz
│   ├── train_cluster.npz, val_cluster.npz, test_cluster.npz
│   └── adj_mat.pkl, adj_mat_cluster.pkl, transmit.csv
└── XiAn_City/
    ├── train.npz, val.npz, test.npz
    ├── train_cluster.npz, val_cluster.npz, test_cluster.npz
    └── adj_mat.pkl, adj_mat_cluster.pkl, transmit.csv
```

NPZ 包含 `x`、`y` 数组，维度为 [样本、时间、节点、特征]；道路输入 1 维、区域输入 2 维。邻接矩阵 pickle 格式为 `(sensor_ids, sensor_id_to_ind, adjacency)`，`transmit.csv` 为道路到区域的归属矩阵。仅加载可信的数据及模型检查点。也可用 `--data-dir` 指定实际目录。

## 3. 快速开始

统一使用项目根目录的 `run.py`，无需手动调整模型维度。默认设备为 `cuda:0`。

### 3.1 联合训练与公平基线

```bash
python run.py train --city jinan --model H_GCN --device cuda:0 --save outputs/jinan/hgcn
python run.py train --city jinan --model Distill_ESHGCN --device cuda:0 --save outputs/jinan/coevo
python run.py train --city xian --model H_GCN --device cuda:0 --save outputs/xian/hgcn
python run.py train --city xian --model Distill_ESHGCN --device cuda:0 --save outputs/xian/coevo
```

`H_GCN` 为匹配配置下的原始分层基线，`Distill_ESHGCN` 为 CoEvo-MCGCN 联合训练，`ESHGCN` 为独立稀疏模型。训练仅依据验证集选择检查点和集成比例，不按测试集结果选择模型。使用 `--dry-run` 查看完整命令。

### 3.2 最终学生微调

已具有可信的联合训练检查点时，可直接执行微调。以济南为例：

```bash
python run.py finetune --city jinan --parent outputs/jinan/coevo/Distill_ESHGCN/best_checkpoint.pt --output outputs/jinan/student --device cuda:0
```

稀疏学生保留原有剪枝掩码，教师冻结；采用三个预设种子（42、43、44），各从相同联合检查点开始进行 50 个训练批次的监督微调。结果分别写入 `off42_student.pt`、`off43_student.pt`、`off44_student.pt`，不覆盖原检查点。

### 3.3 模型评估

```bash
python run.py evaluate --city jinan --baseline outputs/jinan/hgcn/H_GCN/best_checkpoint.pt --parent outputs/jinan/coevo/Distill_ESHGCN/best_checkpoint.pt --student42 outputs/jinan/student/off42_student.pt --student43 outputs/jinan/student/off43_student.pt --student44 outputs/jinan/student/off44_student.pt --output outputs/jinan/eval --device cuda:0
```

西安同理，将城市设为 `xian` 并使用该城市检查点和新输出目录。默认 `--mode new-run` 使用新训练检查点的验证集最优比例，不根据测试结果重新调整。复核论文原始锁定实验时，微调指定 `--mode locked`；评估指定 `--mode locked --reference-dir references/jinan`，该私有目录须包含原始 `protocol.json` 和 `val_summary.csv`，验证集检查通过后才进行测试。原始参考文件不随源码发布。

## 4. 复现配置

| 参数 | 取值 |
| --- | --- |
| 批大小 / 隐藏维度 | 32 / 64 |
| 初始学习率 / 权重衰减 | 0.001 / 0.0002 |
| Dropout / 剪枝比例 | 0.3 / 0.4 |
| 蒸馏权重 / 训练种子 | 10 / 1 |
| 最大学习轮数 / 早停耐心 | 100 / 12 |
| 最终微调 | 50 批次，学习率 1e-5，种子 42/43/44 |
| 原始锁定 Student:Teacher 比例 | JiNan 0.30:0.70；XiAn 0.40:0.60 |

联合训练使用逐步增加的预测步长权重，最终集成比例在验证集上选定后保持固定。三组学生和集成预测的指标分别汇总并报告均值与样本标准差。

评估指标为 MAE、RMSE、MAPE，按 12 个预测步长分别统计后取平均，掩掉零值真实标签并排除填充样本。CSV 的 `MAPE_fraction` 为小数形式（乘以 100 后为百分比）。验证集结果与测试集结果分别输出，避免混淆。详细设置位于 `configs/`。

## 5. 代码结构

```text
CoEvo-MCGCN/
├── coevo/
│   ├── train.py             # 联合训练及匹配基线
│   ├── joint_engine.py      # 协同训练与蒸馏引擎
│   ├── checkpoint.py        # 检查点与模型加载
│   ├── metrics.py           # 掩码评估指标
│   └── pipeline.py          # 最终学生微调与评估
├── configs/                # JiNan、XiAn 配置
├── docs/                   # 复现说明与源码校验
├── model.py                # 模型结构
├── engine.py               # 基础训练引擎
├── util.py / utils.py      # 数据处理、图结构与网络组件
├── sparse_activations.py   # 稀疏激活
├── plot_topology.py        # 剪枝权重的可视化
├── run.py                  # 统一运行入口
├── requirements.txt
└── CITATION.cff
```

## 6. 引用与致谢

若使用本仓库，请引用 CoEvo-MCGCN 论文（正式发表信息以最终版本为准）。本方法的基础分层图卷积实现来自：

Guo, K., Hu, Y., Sun, Y., Qian, S., Gao, J., & Yin, B. (2021). *Hierarchical Graph Convolution Network for Traffic Forecasting*. AAAI 2021.
[原始 HGCN 实现](https://github.com/guokan987/HGCN) · [论文 DOI](https://doi.org/10.1609/aaai.v35i1.16088)。

本仓库不对第三方代码另行授予许可证，使用时须遵守适用的原始授权及数据使用条件。复现详情见 [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md)。
