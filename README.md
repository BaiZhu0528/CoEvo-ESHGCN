# CoEvo-MCGCN

交通预测代码。在分层图卷积网络（宏观-微观双层图结构）的基础上，加入了**图稀疏化、权重剪枝、剪枝 + 知识蒸馏**等改进，用于在保持预测精度的同时减小模型体积。

## 环境依赖

- Python ≥ 3.8
- PyTorch ≥ 1.8（推荐 CUDA）

```bash
pip install torch numpy scipy pandas scikit-learn matplotlib geoopt
# 可选（仅用于 FLOPs 统计）
pip install thop
```

## 快速开始

**运行基线模型**（不使用区域/聚类数据的模型）：

```bash
python train.py --model gwnet --data data/XiAn_City --adjdata data/XiAn_City/adj_mat.pkl --num_nodes 792 --force True
```

**运行分层模型**（H_GCN / ESHGCN / Distill_ESHGCN）：

```bash
# 单稀疏模型
python train_h.py --model ESHGCN --data data/XiAn_City --num_nodes 792 --cluster_nodes 20

# 剪枝 + 蒸馏（稀疏学生 + 稠密教师）
python train_h.py --model Distill_ESHGCN --data data/XiAn_City --num_nodes 792 --cluster_nodes 20

# 原始分层模型
python train_h.py --model H_GCN --data data/XiAn_City --num_nodes 792 --cluster_nodes 20
```

> 默认数据集为 `data/JiNan_City`（561 个节点）。切换数据集时需同步修改 `--data`、`--adjdata`、`--adjdatacluster`、`--transmit`、`--num_nodes`、`--cluster_nodes`。

训练权重保存在 `./garage/<城市>/<模型>/` 下，最终预测结果、注意力矩阵和真实值以 `.npz` 形式保存。

## 支持的模型

`train.py`：`gwnet`、`ASTGCN_Recent`、`GRCN`、`Gated_STGCN`、`OGCRNN`、`OTSGGCN`、`LSTM`、`GRU`、`GMAN`、`WaveNet`、`STGAN`、`STG_Mamba`、`TimeMixer`、`H_GCN_wh`

`train_h.py`：`H_GCN`、`ESHGCN`、`Distill_ESHGCN`

## 代码结构

```
├── data/                    # 数据集（XiAn_City / JiNan_City ）
├── util.py                  # 数据读取、邻接矩阵构建、评估指标
├── utils.py                 # 神经网络基础模块
├── model.py                 # 模型定义
├── engine.py                # 训练引擎
├── sparse_activations.py    # Sparsemax 稀疏激活
├── train.py                 # 运行基线模型
└── train_h.py               # 运行分层模型（含剪枝与蒸馏）
```

## 数据集

数据文件体积较大（约 3 GB），不随代码提交，请从网盘下载后解压到项目根目录，得到 `data/` 文件夹即可运行。

> 网盘链接：链接: https://pan.baidu.com/s/1wFFRVv9laBSxYw80m1RgGQ?pwd=0528 提取码: 0528

| 数据集      | 类型               | 节点数 |
|-------------|--------------------|:------:|
| XiAn_City   | 滴滴网约车轨迹速度 | 792    |
| JiNan_City  | 滴滴网约车轨迹速度 | 561    |


## 评估指标

- MAE / MAPE / RMSE（12 个预测步长的平均值）
- 稀疏率、压缩比、模型磁盘大小、理论 FLOPs（剪枝模型额外输出）
