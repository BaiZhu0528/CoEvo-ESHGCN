import torch
import numpy as np
import argparse
import time
import util
import matplotlib.pyplot as plt
from engine import *
import os
import shutil
import random
import copy


# 模型参数量和内存占用辅助函数
def count_parameters(model):
    """计算模型的总参数量 (密集参数量)。"""
    # 统计所有参数 (包括不可训练参数，但通常主要为可训练参数)
    total_params = sum(p.numel() for p in model.parameters())
    return total_params


def count_sparse_parameters(model):
    """
    计算剪枝后模型的实际非零参数量。
    """
    sparse_params = 0
    total_weights = 0

    # 遍历所有命名参数
    for name, param in model.named_parameters():
        if 'bias' not in name and 'nodevec' not in name and 'h' not in name and 'bn' not in name and param.requires_grad:
            # 统计非零元素数量（即剪枝后留下的参数）
            sparse_params += torch.count_nonzero(param.data).item()
            # 统计总元素数量
            total_weights += param.numel()

    # 如果模型中没有可剪枝的权重（极少情况），返回总参数量作为稀疏参数
    if total_weights == 0:
        total_params = count_parameters(model)
        return total_params, total_params

    return sparse_params, total_weights


def calculate_model_size(model, temp_file_path):
    """
    计算模型在磁盘上的占用大小（支持稀疏 state_dict）。
    """
    # 创建优化 state_dict：优先稀疏版本
    state_dict = model.state_dict()
    sparse_state = {}
    for name, param in state_dict.items():
        sparse_attr = name.replace('.', '_') + '_sparse'
        if hasattr(model, sparse_attr):
            sparse_state[name] = getattr(model, sparse_attr)  # 用稀疏替换
        else:
            sparse_state[name] = param  # 原样（bias 等非权重）

    # 保存（PyTorch 压缩 sparse）
    torch.save(sparse_state, temp_file_path)

    # 获取大小
    size_bytes = os.path.getsize(temp_file_path)
    size_mb = size_bytes / (1024 * 1024)
    os.remove(temp_file_path)

    return size_mb


parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cuda:0', help='')
parser.add_argument('--data', type=str, default='data/JiNan_City', help='data path')
parser.add_argument('--adjdata', type=str, default='data/JiNan_City/adj_mat.pkl', help='adj data path')
parser.add_argument('--adjtype', type=str, default='doubletransition', help='adj type')
parser.add_argument('--seq_length', type=int, default=12, help='')
parser.add_argument('--nhid', type=int, default=32, help='')
parser.add_argument('--in_dim', type=int, default=1, help='inputs dimension')
parser.add_argument('--num_nodes', type=int, default=561, help='number of nodes')
parser.add_argument('--batch_size', type=int, default=64, help='batch size')
parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--weight_decay', type=float, default=0.0001, help='weight decay rate')
parser.add_argument('--epochs', type=int, default=50, help='')
parser.add_argument('--print_every', type=int, default=50, help='')
parser.add_argument('--force', type=str, default=False, help="remove params dir", required=False)
parser.add_argument('--save', type=str, default='./garage/JiNan_City', help='save path')
parser.add_argument('--expid', type=int, default=1, help='experiment id')
parser.add_argument('--model', type=str, default='STG_Mamba', help='adj type')
parser.add_argument('--decay', type=float, default=0.92, help='decay rate of learning rate ')

args = parser.parse_args()
##model repertition
seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


def main():
    # set seed
    # torch.manual_seed(args.seed)
    # np.random.seed(args.seed)
    # load data
    device = torch.device(args.device)
    sensor_ids, sensor_id_to_ind, adj_mx = util.load_adj(args.adjdata, args.adjtype)
    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    # scaler = dataloader['scaler']
    supports = [torch.tensor(i).to(device) for i in adj_mx]

    print(args)
    if args.model == 'gwnet':
        engine = trainer1(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'ASTGCN_Recent':
        engine = trainer2(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'GRCN':
        engine = trainer3(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'Gated_STGCN':
        engine = trainer4(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'H_GCN_wh':
        engine = trainer5(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )

    elif args.model == 'OGCRNN':
        engine = trainer8(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'OTSGGCN':
        engine = trainer9(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, args.decay
                          )
    elif args.model == 'LSTM':
        engine = trainer10(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                           args.learning_rate, args.weight_decay, device, supports, args.decay
                           )
    elif args.model == 'GRU':
        engine = trainer11(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                           args.learning_rate, args.weight_decay, device, supports, args.decay
                           )
    elif args.model == 'GMAN':
        engine = trainer_GMAN(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                              args.learning_rate, args.weight_decay, device, supports, args.decay)

    elif args.model == 'WaveNet':
        engine = trainer_WaveNet(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                                 args.learning_rate, args.weight_decay, device, supports, args.decay)

    elif args.model == 'STGAN':
        engine = trainer_GAN(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                             args.learning_rate, args.weight_decay, device, supports, args.decay)
    elif args.model == 'STG_Mamba':
        engine = trainer_STGMamba(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                                  args.learning_rate, args.weight_decay, device, supports, args.decay)

    elif args.model == 'TimeMixer':
        engine = trainer_TimeMixer(args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                                   args.learning_rate, args.weight_decay, device, supports, args.decay)
    # --- 新增代码结束 ---
    # check parameters file
    params_path = args.save + "/" + args.model
    if os.path.exists(params_path) and not args.force:
        raise SystemExit("Params folder exists! Select a new params path please!")
    else:
        if os.path.exists(params_path):
            shutil.rmtree(params_path)
        os.makedirs(params_path)
        print('Create params directory %s' % (params_path))

    print("start training...", flush=True)
    his_loss = []
    val_time = []
    train_time = []
    for i in range(1, args.epochs + 1):
        # if i % 10 == 0:
        # lr = max(0.000002,args.learning_rate * (0.1 ** (i // 10)))
        # for g in engine.optimizer.param_groups:
        # g['lr'] = lr
        train_loss = []
        train_mae = []
        train_mape = []
        train_rmse = []
        t1 = time.time()
        dataloader['train_loader'].shuffle()
        for iter, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
            trainx = torch.Tensor(x).to(device)
            trainx = trainx.transpose(1, 3)
            trainy = torch.Tensor(y).to(device)
            trainy = trainy.transpose(1, 3)
            metrics = engine.train(trainx, trainy[:, 0, :, :])
            train_loss.append(metrics[0])
            train_mae.append(metrics[1])
            train_mape.append(metrics[2])
            train_rmse.append(metrics[3])
            # if iter % args.print_every == 0 :
            #   log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
            #  print(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]),flush=True)
        t2 = time.time()
        train_time.append(t2 - t1)
        # validation
        valid_loss = []
        valid_mae = []
        valid_mape = []
        valid_rmse = []

        s1 = time.time()

        for iter, (x, y) in enumerate(dataloader['val_loader'].get_iterator()):
            testx = torch.Tensor(x).to(device)
            testx = testx.transpose(1, 3)
            testy = torch.Tensor(y).to(device)
            testy = testy.transpose(1, 3)
            metrics = engine.eval(testx, testy[:, 0, :, :])
            valid_loss.append(metrics[0])
            valid_mae.append(metrics[1])
            valid_mape.append(metrics[2])
            valid_rmse.append(metrics[3])
        s2 = time.time()
        log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
        print(log.format(i, (s2 - s1)))
        val_time.append(s2 - s1)
        mtrain_loss = np.mean(train_loss)
        mtrain_mae = np.mean(train_mae)
        mtrain_mape = np.mean(train_mape)
        mtrain_rmse = np.mean(train_rmse)

        mvalid_loss = np.mean(valid_loss)
        mvalid_mae = np.mean(valid_mae)
        mvalid_mape = np.mean(valid_mape)
        mvalid_rmse = np.mean(valid_rmse)
        his_loss.append(mvalid_loss)

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
        print(log.format(i, mtrain_loss, mtrain_mae, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mae, mvalid_mape,
                         mvalid_rmse, (t2 - t1)), flush=True)
        torch.save(engine.model.state_dict(),
                   params_path + "/" + args.model + "_epoch_" + str(i) + "_" + str(round(mvalid_loss, 2)) + ".pth")
    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    # testing
    # testing
    bestid = np.argmin(his_loss)
    engine.model.load_state_dict(torch.load(
        params_path + "/" + args.model + "_epoch_" + str(bestid + 1) + "_" + str(round(his_loss[bestid], 2)) + ".pth"))
    engine.model.eval()

    outputs = []
    # --- 1. 处理真实值 (Ground Truth) ---
    realy = torch.Tensor(dataloader['y_test']).to(device)
    # 目标形状: [Batch, Num_Nodes, Seq_Len] 即 [B, 792, 12]

    # 如果是 4 维 [B, T, N, C] 或 [B, C, N, T]
    if realy.dim() == 4:
        # 假设常见情况 [B, T, N, C] -> [B, C, N, T]
        if realy.shape[1] == args.seq_length:
            realy = realy.transpose(1, 3)
        # 取第0个特征通道 -> [B, N, T]
        realy = realy[:, 0, :, :]

        # 再次检查，确保是 [B, N, T]
    if realy.shape[1] == args.seq_length and realy.shape[2] == args.num_nodes:
        realy = realy.transpose(1, 2)  # [B, T, N] -> [B, N, T]

    # --- 2. 生成预测值 (Prediction) ---
    for iter, (x, y) in enumerate(dataloader['test_loader'].get_iterator()):
        testx = torch.Tensor(x).to(device)
        testx = testx.transpose(1, 3)  # [B, C, N, T]

        with torch.no_grad():
            preds, spatial_at, parameter_adj = engine.model(testx)

            # --- 核心修复逻辑：统一输出形状 ---
            # WaveNet/GMAN 可能输出 [B, 12, N, 13] 或 [B, 12, N, 1]
            # 我们需要 [B, N, 12]

            # 1. 如果是 4 维，取最后一个时间步 (处理 Padding 导致的 T>1)
            if preds.dim() == 4:
                preds = preds[..., -1]  # 变成 [B, 12, N]

            # 2. 如果维度是 [B, 12, N]，转置为 [B, N, 12]
            if preds.shape[1] == args.seq_length and preds.shape[2] == args.num_nodes:
                preds = preds.transpose(1, 2)

            # 3. 如果维度是 [B, N, 12]，保持不变

        outputs.append(preds)

    yhat = torch.cat(outputs, dim=0)
    yhat = yhat[:realy.size(0), ...]  # 对齐样本数量

    print("Training finished")
    print("The valid loss on best model is", str(round(his_loss[bestid], 4)))

    # --- 3. 计算指标 ---
    amae = []
    amape = []
    armse = []
    prediction = yhat

    # 调试打印，确保形状对齐
    print(f"Final Prediction shape: {prediction.shape}")  # 应该是 [Total, 792, 12]
    print(f"Final Realy shape: {realy.shape}")  # 应该是 [Total, 792, 12]

    for i in range(args.seq_length):
        pred = prediction[:, :, i]  # [Total, N]
        real = realy[:, :, i]  # [Total, N]
        metrics = util.metric(pred, real)
        log = 'Evaluate best model on test data for horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
        print(log.format(i + 1, metrics[0], metrics[1], metrics[2]))
        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])

    log = 'On average over 12 horizons, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'
    print(log.format(np.mean(amae), np.mean(amape), np.mean(armse)))

    # --- 4. 打印压缩率 (保持原有逻辑) ---
    print(f"\n--- Model Compression Metrics ---")
    total_params = count_parameters(engine.model)
    print(f"Total Parameters (密集的/基线): {total_params:,}")

    if args.model == 'H_GCN_P':
        sparse_params, total_weights = count_sparse_parameters(engine.model)
        estimated_sparse_mb = (sparse_params * 4 + sparse_params * 8 * 2) / (1024 * 1024)
        print(f"Estimated Sparse Disk Size: {estimated_sparse_mb:.2f} MB")
        if total_weights > 0:
            sparsity_rate = 1.0 - (sparse_params / total_weights)
            compression_ratio = total_weights / sparse_params if sparse_params > 0 else float('inf')
        else:
            sparsity_rate = 0.0
            compression_ratio = 1.0
        print(f"Non-Zero Parameters (稀疏/非零): {sparse_params:,}")
        print(f"Actual Sparsity Rate (实际稀疏率): {sparsity_rate:.4f}")
        print(f"Compression Ratio (压缩比): {compression_ratio:.2f}x")

    temp_file_path = os.path.join(params_path, f"{args.model}_temp_size_check.pth")
    model_size_mb = calculate_model_size(engine.model, temp_file_path)
    print(f"Model Size on Disk (MB): {model_size_mb:.4f} MB")
    print(f"---------------------------------")

    # --- 5. 安全保存结果 (修复 NoneType 报错) ---
    torch.save(engine.model.state_dict(), params_path + "/" + args.model + "_exp" + str(args.expid) + "_best_" + str(
        round(his_loss[bestid], 2)) + ".pth")
    prediction_path = params_path + "/" + args.model + "_prediction_results"

    # 类型转换处理
    if isinstance(realy, torch.Tensor):
        ground_truth = realy.cpu().detach().numpy()
    else:
        ground_truth = realy

    if isinstance(prediction, torch.Tensor):
        prediction_np = prediction.cpu().detach().numpy()
    else:
        prediction_np = prediction

    # 安全处理可能为 None 的注意力矩阵
    if spatial_at is not None and isinstance(spatial_at, torch.Tensor):
        spatial_at_np = spatial_at.cpu().detach().numpy()
    else:
        spatial_at_np = np.array([0])

    if parameter_adj is not None and isinstance(parameter_adj, torch.Tensor):
        parameter_adj_np = parameter_adj.cpu().detach().numpy()
    else:
        parameter_adj_np = np.array([0])

    np.savez_compressed(
        os.path.normpath(prediction_path),
        prediction=prediction_np,
        spatial_at=spatial_at_np,
        parameter_adj=parameter_adj_np,
        ground_truth=ground_truth
    )
    print(f"Results saved to {prediction_path}.npz")


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))
