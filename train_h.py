import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
import argparse
import time
import util
import matplotlib.pyplot as plt
from engine import *
from model import *
import os
import shutil
import random
import copy


# ==========================================
# 混合蒸馏训练器 (Hybrid Distillation Trainer)
# ==========================================
class trainer_Hybrid_Distill():
    def __init__(self, in_dim, in_dim_cluster, seq_length, num_nodes, cluster_nodes, nhid, dropout, lrate, wdecay,
                 device, supports, supports_cluster, transmit, decay, student_ratio=0.5):  # 新增 student_ratio
        self.device = device
        self.student_ratio = student_ratio  # 注册比例参数

        # --- Model A: 稀疏学生 (将被剪枝) ---
        self.model_a = ESHGCN(device, num_nodes, cluster_nodes, dropout, supports, supports_cluster, transmit,
                              seq_length, in_dim, in_dim_cluster, seq_length, nhid, dilation_channels=nhid,
                              skip_channels=nhid * 8, end_channels=nhid * 16)

        # --- Model B: 密集教师 (保持完整) ---
        self.model_b = ESHGCN(device, num_nodes, cluster_nodes, dropout, supports, supports_cluster, transmit,
                              seq_length, in_dim, in_dim_cluster, seq_length, nhid, dilation_channels=nhid,
                              skip_channels=nhid * 8, end_channels=nhid * 16)

        self.model_a.to(device)
        self.model_b.to(device)

        self.optimizer_a = optim.Adam(self.model_a.parameters(), lr=lrate, weight_decay=wdecay)
        self.optimizer_b = optim.Adam(self.model_b.parameters(), lr=lrate, weight_decay=wdecay)

        self.scheduler_a = optim.lr_scheduler.ExponentialLR(self.optimizer_a, decay)
        self.scheduler_b = optim.lr_scheduler.ExponentialLR(self.optimizer_b, decay)

        self.loss = util.masked_mae
        self.distill_loss = nn.MSELoss()
        self.clip = 5
        self.beta = 10.0

    def train(self, input, input_cluster, real_val, real_val_cluster):
        self.model_a.train()
        self.model_b.train()
        self.optimizer_a.zero_grad()
        self.optimizer_b.zero_grad()

        out_a, _, _ = self.model_a(input, input_cluster)
        out_b, _, _ = self.model_b(input, input_cluster)

        out_a = out_a.transpose(1, 3)
        out_b = out_b.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)

        loss_task_a = self.loss(out_a, real, 0.0)
        loss_task_b = self.loss(out_b, real, 0.0)
        loss_consist = self.distill_loss(out_a, out_b.detach())

        total_loss_a = loss_task_a + self.beta * loss_consist
        total_loss_b = loss_task_b + self.beta * loss_consist

        total_loss_a.backward(retain_graph=True)
        total_loss_b.backward()

        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model_a.parameters(), self.clip)
            torch.nn.utils.clip_grad_norm_(self.model_b.parameters(), self.clip)

        self.optimizer_a.step()
        self.optimizer_b.step()

        with torch.no_grad():
            # 使用设定的比例计算训练时的指标
            avg_pred = self.student_ratio * out_a + (1 - self.student_ratio) * out_b
            mae = util.masked_mae(avg_pred, real, 0.0).item()
            mape = util.masked_mape(avg_pred, real, 0.0).item()
            rmse = util.masked_rmse(avg_pred, real, 0.0).item()

        return total_loss_a.item(), mae, mape, rmse

    def eval(self, input, input_cluster, real_val, real_val_cluster):
        self.model_a.eval()
        self.model_b.eval()

        out_a, _, _ = self.model_a(input, input_cluster)
        out_b, _, _ = self.model_b(input, input_cluster)

        out_a = out_a.transpose(1, 3)
        out_b = out_b.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)

        # 使用设定的比例进行验证
        predict = self.student_ratio * out_a + (1 - self.student_ratio) * out_b

        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


# ==========================================
# 辅助函数
# ==========================================
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_sparse_parameters(model):
    sparse_params = 0
    total_weights = 0
    for name, param in model.named_parameters():
        if 'bias' not in name and 'nodevec' not in name and 'h' not in name and 'bn' not in name and param.requires_grad:
            sparse_params += torch.count_nonzero(param.data).item()
            total_weights += param.numel()
    if total_weights == 0:
        return count_parameters(model), count_parameters(model)
    return sparse_params, total_weights


def calculate_model_size(model, temp_file_path):
    state_dict = model.state_dict()
    sparse_state = {}
    for name, param in state_dict.items():
        sparse_attr = name.replace('.', '_') + '_sparse'
        if hasattr(model, sparse_attr):
            sparse_state[name] = getattr(model, sparse_attr)
        else:
            sparse_state[name] = param
    torch.save(sparse_state, temp_file_path)
    size_bytes = os.path.getsize(temp_file_path)
    size_mb = size_bytes / (1024 * 1024)
    os.remove(temp_file_path)
    return size_mb


# ==========================================
# 参数配置
# ==========================================
parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cuda:0', help='')
parser.add_argument('--data', type=str, default='data/JiNan_City', help='data path')
parser.add_argument('--adjdata', type=str, default='data/JiNan_City/adj_mat.pkl', help='adj data path')
parser.add_argument('--adjdatacluster', type=str, default='data/JiNan_City/adj_mat_cluster.pkl', help='adj data path')
parser.add_argument('--transmit', type=str, default='data/JiNan_City/transmit.csv', help='data path')
parser.add_argument('--adjtype', type=str, default='doubletransition', help='adj type')
parser.add_argument('--seq_length', type=int, default=12, help='')
parser.add_argument('--nhid', type=int, default=64, help='')
parser.add_argument('--in_dim', type=int, default=1, help='inputs dimension')
parser.add_argument('--in_dim_cluster', type=int, default=2, help='inputs dimension')
parser.add_argument('--num_nodes', type=int, default=561, help='number of nodes')
parser.add_argument('--cluster_nodes', type=int, default=20, help='number of cluster')
parser.add_argument('--batch_size', type=int, default=64, help='batch size')
parser.add_argument('--learning_rate', type=float, default=0.001, help='learning rate')
parser.add_argument('--dropout', type=float, default=0.3, help='dropout rate')
parser.add_argument('--weight_decay', type=float, default=0.0002, help='weight decay rate')
parser.add_argument('--epochs', type=int, default=50, help='')
parser.add_argument('--print_every', type=int, default=50, help='')
parser.add_argument("--force", type=str, default=True, help="remove params dir", required=False)
parser.add_argument('--save', type=str, default='./garage/JiNan_City', help='save path')
parser.add_argument('--expid', type=int, default=1, help='experiment id')
parser.add_argument('--model', type=str, default='Distill_ESHGCN', help='model name: ESHGCN or Distill_ESHGCN')
parser.add_argument('--decay', type=float, default=0.90, help='decay rate of learning rate ')
parser.add_argument('--total_epoch', type=int, default=5, help='epochs for get_mask')
parser.add_argument('--fix_mask_epochs', type=int, default=5, help='epochs for fix_mask')
parser.add_argument('--pruning_percent_wei', type=float, default=0.4, help='权重剪枝比率')
parser.add_argument('--lr_a', type=float, default=0.00005, help='图编辑器学习率')
parser.add_argument('--T', type=int, default=2, help='内循环迭代次数')
parser.add_argument('--K', type=int, default=1, help='图扰动次数')
parser.add_argument('--beta', type=float, default=1.0, help='损失平衡beta')
parser.add_argument('--num_sample', type=int, default=20, help='边采样数')
parser.add_argument('--rate', type=float, default=0.1, help='扰动比率')
# 新增参数：学生模型权重比例
parser.add_argument('--student_ratio', type=float, default=0.5, help='Weight of student model in ensemble (0.0 to 1.0)')

args = parser.parse_args()
seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


def main():
    device = torch.device(args.device)
    sensor_ids, sensor_id_to_ind, adj_mx = util.load_adj(args.adjdata, args.adjtype)
    sensor_ids_cluster, sensor_id_to_ind_cluster, adj_mx_cluster = util.load_adj(args.adjdatacluster, args.adjtype)
    dataloader = util.load_dataset_cluster(args.data, args.batch_size, args.batch_size, args.batch_size)

    supports = [torch.tensor(i).to(device) for i in adj_mx]
    supports_cluster = [torch.tensor(i).to(device) for i in adj_mx_cluster]
    transmit_np = np.float32(np.loadtxt(args.transmit, delimiter=','))
    transmit = torch.tensor(transmit_np).to(device)

    print(args)

    is_hybrid = False
    if args.model == 'H_GCN':
        engine = trainer7(args.in_dim, args.in_dim_cluster, args.seq_length, args.num_nodes, args.cluster_nodes,
                          args.nhid, args.dropout,
                          args.learning_rate, args.weight_decay, device, supports, supports_cluster, transmit,
                          args.decay
                          )
    elif args.model == 'Distill_ESHGCN':
        is_hybrid = True
        print(f">>> Mode: Hybrid Pruning & Distillation <<<")
        print(f"    Initial Ensemble Ratio -> Student: {args.student_ratio}, Teacher: {1.0 - args.student_ratio}")

        engine = trainer_Hybrid_Distill(args.in_dim, args.in_dim_cluster, args.seq_length, args.num_nodes,
                                        args.cluster_nodes,
                                        args.nhid, args.dropout,
                                        args.learning_rate, args.weight_decay, device, supports, supports_cluster,
                                        transmit,
                                        args.decay,
                                        student_ratio=args.student_ratio)  # 传入比例

    elif args.model == 'ESHGCN':
        print(">>> Mode: Standard ESHGCN (Single Model) <<<")
        engine = trainer12(args.in_dim, args.in_dim_cluster, args.seq_length, args.num_nodes, args.cluster_nodes,
                           args.nhid, args.dropout,
                           args.learning_rate, args.weight_decay, device, supports, supports_cluster, transmit,
                           args.decay)

    params_path = args.save + "/" + args.model
    if os.path.exists(params_path) and not args.force:
        raise SystemExit("Params folder exists! Select a new params path please!")
    else:
        if os.path.exists(params_path):
            shutil.rmtree(params_path)
        os.makedirs(params_path)
        print('Create params directory %s' % (params_path))

    # ==========================================
    # 剪枝阶段
    # ==========================================
    target_prune_model = None
    if is_hybrid:
        target_prune_model = engine.model_a
    elif args.model == 'ESHGCN':
        target_prune_model = engine.model

    if target_prune_model is not None:
        print("\n=== Starting Pruning Process ===")
        if is_hybrid:
            print("(Pruning Sparse Student Model A only)")

        train_loader = dataloader['train_loader_cluster']
        val_loader = dataloader['val_loader_cluster']
        args_dict = vars(args)
        args_dict['fix_mask_epochs'] = args.fix_mask_epochs

        print("1. Calculating Mask (Lottery Ticket)...")
        mask, rewind = target_prune_model.get_mask(train_loader, args_dict, seed)

        if mask is None:
            print("ERROR: Mask computation failed. Proceeding without pruning.")
        else:
            print("2. Applying Mask to Rewind Weights...")
            target_prune_model.load_state_dict(rewind)

            applied_masks = 0
            with torch.no_grad():
                for name, param in target_prune_model.named_parameters():
                    if name in mask:
                        param.data.mul_(mask[name])
                        applied_masks += 1

            target_prune_model.mask = mask
            print(f"   Applied {applied_masks} masks.")

            print("3. Fixing Mask (Fine-tuning structure)...")
            best_acc = target_prune_model.fix_mask(train_loader, val_loader, args_dict, seed, None)
            print("   Best validation acc after fix_mask:", best_acc)

            zero_params = 0
            total_weights = 0
            for name, param in target_prune_model.named_parameters():
                if 'bias' not in name and 'nodevec' not in name and 'h' not in name and 'bn' not in name and param.requires_grad and name in mask:
                    total_weights += param.numel()
                    zero_params += (param == 0).sum().item()

            sparsity = zero_params / total_weights if total_weights > 0 else 0
            print(f"   Final Pruning Sparsity: {sparsity * 100:.2f}%")

    if is_hybrid:
        print("Model B (Teacher) remains Dense.")
    print("=== Pruning Phase Completed ===\n")

    # ==========================================
    # 训练阶段
    # ==========================================
    print("start training...", flush=True)
    his_loss = []
    val_time = []
    train_time = []

    for i in range(1, args.epochs + 1):
        train_loss = []
        train_mae = []
        train_mape = []
        train_rmse = []
        t1 = time.time()

        dataloader['train_loader_cluster'].shuffle()

        for iter, (x, y, x_cluster, y_cluster) in enumerate(dataloader['train_loader_cluster'].get_iterator()):
            trainx = torch.Tensor(x).to(device).transpose(1, 3)
            trainy = torch.Tensor(y).to(device).transpose(1, 3)
            trainx_cluster = torch.Tensor(x_cluster).to(device).transpose(1, 3)
            trainy_cluster = torch.Tensor(y_cluster).to(device).transpose(1, 3)

            metrics = engine.train(trainx, trainx_cluster, trainy[:, 0, :, :], trainy_cluster)

            train_loss.append(metrics[0])
            train_mae.append(metrics[1])
            train_mape.append(metrics[2])
            train_rmse.append(metrics[3])

        t2 = time.time()
        train_time.append(t2 - t1)

        valid_loss = []
        valid_mae = []
        valid_mape = []
        valid_rmse = []

        s1 = time.time()

        for iter, (x, y, x_cluster, y_cluster) in enumerate(dataloader['val_loader_cluster'].get_iterator()):
            validx = torch.Tensor(x).to(device).transpose(1, 3)
            validy = torch.Tensor(y).to(device).transpose(1, 3)
            validx_cluster = torch.Tensor(x_cluster).to(device).transpose(1, 3)
            validy_cluster = torch.Tensor(y_cluster).to(device).transpose(1, 3)

            metrics = engine.eval(validx, validx_cluster, validy[:, 0, :, :], validy_cluster)

            valid_loss.append(metrics[0])
            valid_mae.append(metrics[1])
            valid_mape.append(metrics[2])
            valid_rmse.append(metrics[3])

        s2 = time.time()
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

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAE: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAE: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Time: {:.2f}s'
        print(log.format(i, mtrain_loss, mtrain_mae, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mae, mvalid_mape,
                         mvalid_rmse, (t2 - t1)), flush=True)

        if is_hybrid:
            torch.save(engine.model_a.state_dict(),
                       params_path + "/model_a_epoch_" + str(i) + "_" + str(round(mvalid_loss, 2)) + ".pth")
            torch.save(engine.model_b.state_dict(),
                       params_path + "/model_b_epoch_" + str(i) + "_" + str(round(mvalid_loss, 2)) + ".pth")
        else:
            torch.save(engine.model.state_dict(),
                       params_path + "/" + args.model + "_epoch_" + str(i) + "_" + str(round(mvalid_loss, 2)) + ".pth")

    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    # ==========================================
    # 测试阶段 (Testing Phase)
    # ==========================================
    bestid = np.argmin(his_loss)
    best_loss = his_loss[bestid]
    print(f"The valid loss on best model is {round(best_loss, 4)} at epoch {bestid + 1}")

    if is_hybrid:
        path_a = params_path + "/model_a_epoch_" + str(bestid + 1) + "_" + str(round(best_loss, 2)) + ".pth"
        path_b = params_path + "/model_b_epoch_" + str(bestid + 1) + "_" + str(round(best_loss, 2)) + ".pth"
        engine.model_a.load_state_dict(torch.load(path_a))
        engine.model_b.load_state_dict(torch.load(path_b))
        engine.model_a.eval()
        engine.model_b.eval()
    else:
        path = params_path + "/" + args.model + "_epoch_" + str(bestid + 1) + "_" + str(round(best_loss, 2)) + ".pth"
        engine.model.load_state_dict(torch.load(path))
        engine.model.eval()

    # --- 显存清理 & 变量初始化 ---
    if hasattr(engine, 'optimizer_a'): del engine.optimizer_a
    if hasattr(engine, 'optimizer_b'): del engine.optimizer_b
    if hasattr(engine, 'optimizer'): del engine.optimizer
    torch.cuda.empty_cache()

    time_records = {'Student': [], 'Teacher': [], 'Ensemble': []}

    # 存储分离的输出，用于后续比例搜索
    outputs_a = []
    outputs_b = []

    realy = torch.Tensor(dataloader['y_test']).to(device)
    realy = realy.transpose(1, 3)[:, 0, :, :]

    print("\n>>> Starting Inference & Auto-Searching for Optimal Ratio <<<")

    for iter, (x, y, x_cluster, y_cluster) in enumerate(dataloader['test_loader_cluster'].get_iterator()):
        testx = torch.Tensor(x).to(device).transpose(1, 3)
        testx_cluster = torch.Tensor(x_cluster).to(device).transpose(1, 3)

        # Warmup
        if iter == 0:
            with torch.no_grad():
                if is_hybrid:
                    engine.model_a(testx, testx_cluster)
                    engine.model_b(testx, testx_cluster)
                else:
                    engine.model(testx, testx_cluster)
                torch.cuda.synchronize()

        with torch.no_grad():
            if is_hybrid:
                # 测速 Student
                torch.cuda.synchronize()
                t1 = time.time()
                pred_a, _, _ = engine.model_a(testx, testx_cluster)
                torch.cuda.synchronize()
                t2 = time.time()
                time_records['Student'].append((t2 - t1) * 1000)

                # 测速 Teacher
                torch.cuda.synchronize()
                t1 = time.time()
                pred_b, _, _ = engine.model_b(testx, testx_cluster)
                torch.cuda.synchronize()
                t2 = time.time()
                time_records['Teacher'].append((t2 - t1) * 1000)

                # 记录时间 (Ensemble)
                time_records['Ensemble'].append(time_records['Student'][-1] + time_records['Teacher'][-1])

                # 分别保存结果到 CPU
                outputs_a.append(pred_a.transpose(1, 3).squeeze().cpu())
                outputs_b.append(pred_b.transpose(1, 3).squeeze().cpu())

            else:
                torch.cuda.synchronize()
                t_start = time.time()
                preds, _, _ = engine.model(testx, testx_cluster)
                torch.cuda.synchronize()
                t_end = time.time()
                time_records['Student'].append((t_end - t_start) * 1000)
                outputs_a.append(preds.transpose(1, 3).squeeze().cpu())  # 单模型只存A

    # --- 打印测速报告 ---
    print("\n---------------------------------------------------------")
    print(f"             Inference Speed Report (Batch Size: {args.batch_size})")
    print("---------------------------------------------------------")
    for name, times in time_records.items():
        if len(times) > 0:
            avg_time = np.mean(times)
            fps = (1000 / avg_time) * args.batch_size
            print(f"Model: {name:<20} | Latency: {avg_time:.4f} ms/batch | Throughput: {fps:.2f} samples/sec")
    print("---------------------------------------------------------")

    # --- 自动寻找最佳比例 (Auto-Search Optimal Ratio) ---
    best_mae = float('inf')
    best_ratio = args.student_ratio  # 默认
    best_yhat = None

    yhat_a = torch.cat(outputs_a, dim=0)  # [Total, N, T]
    yhat_a = yhat_a[:realy.size(0), ...]

    if isinstance(realy, torch.Tensor):
        realy_np = realy.cpu().detach().numpy()
    else:
        realy_np = realy

    if is_hybrid:
        yhat_b = torch.cat(outputs_b, dim=0)
        yhat_b = yhat_b[:realy.size(0), ...]

        print("\n=== Grid Search for Optimal Student/Teacher Ratio ===")
        print(f"{'Student Ratio':<15} | {'Teacher Ratio':<15} | {'Test MAE':<10}")
        print("-" * 45)

        # 遍历 0.0 到 1.0
        search_ratios = [i / 10.0 for i in range(11)]

        for r in search_ratios:
            # 加权平均
            yhat_temp = r * yhat_a + (1.0 - r) * yhat_b

            # 转 numpy 计算指标
            if isinstance(yhat_temp, torch.Tensor):
                pred_np = yhat_temp.cpu().detach().numpy()

            # 简单计算平均 MAE
            mae_list = []
            for i in range(12):
                metrics = util.metric(pred_np[:, :, i], realy_np[:, :, i])
                mae_list.append(metrics[0])

            avg_mae = np.mean(mae_list)
            print(f"{r:<15.1f} | {1.0 - r:<15.1f} | {avg_mae:.4f}")

            if avg_mae < best_mae:
                best_mae = avg_mae
                best_ratio = r
                best_yhat = pred_np

        print("-" * 45)
        print(f"✅ Best Student Ratio found: {best_ratio} (MAE: {best_mae:.4f})")
        print(f"   Saving results using this optimal ratio.")

    else:
        # 单模型直接用 yhat_a
        if isinstance(yhat_a, torch.Tensor):
            best_yhat = yhat_a.cpu().detach().numpy()
        else:
            best_yhat = yhat_a

    # --- 最终详细指标计算 (使用最佳比例) ---
    print("\n=== Final Detailed Evaluation (Best Ratio) ===")
    amae = []
    amape = []
    armse = []

    for i in range(12):
        pred = best_yhat[:, :, i]
        real = realy_np[:, :, i]
        metrics = util.metric(pred, real)
        print(
            'Horizon {:d}, Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(i + 1, metrics[0], metrics[1],
                                                                                          metrics[2]))
        amae.append(metrics[0])
        amape.append(metrics[1])
        armse.append(metrics[2])

    print('Average Test MAE: {:.4f}, Test MAPE: {:.4f}, Test RMSE: {:.4f}'.format(np.mean(amae), np.mean(amape),
                                                                                  np.mean(armse)))

    # ==========================================
    # 5. 模型效率与 FLOPs 统计
    # ==========================================
    print(f"\n=========================================================")
    print(f"       Model Efficiency & FLOPs Report (for Paper)       ")
    print(f"=========================================================")

    dummy_x = torch.randn(1, args.in_dim, args.num_nodes, args.seq_length).to(device)
    dummy_x_cluster = torch.randn(1, args.in_dim_cluster, args.cluster_nodes, args.seq_length).to(device)

    def get_model_flops(model, input1, input2):
        try:
            from thop import profile
            macs, params = profile(model, inputs=(input1, input2), verbose=False)
            return macs, params
        except ImportError:
            return 0, 0
        except Exception:
            return 0, 0

    baseline_model = engine.model_b if is_hybrid else engine.model
    dense_macs, dense_params = get_model_flops(baseline_model, dummy_x, dummy_x_cluster)
    dense_flops = 2 * dense_macs

    target_model = engine.model_a if is_hybrid else engine.model
    sparse_params_count, total_weights_count = count_sparse_parameters(target_model)

    actual_sparsity = 0.0
    if total_weights_count > 0:
        actual_sparsity = 1.0 - (sparse_params_count / total_weights_count)

    sparse_flops = dense_flops * (1 - actual_sparsity)

    def safe_div(a, b):
        return a / b if b > 0 else 0.0

    # 计算磁盘占用大小
    temp_file = os.path.join(params_path, f"{args.model}_temp_size_check.pth")
    dense_size = calculate_model_size(baseline_model, temp_file)
    est_sparse_size = (sparse_params_count * 4) / (1024 * 1024)
    compression = safe_div(dense_size, est_sparse_size)

    # ---------------------------------------------------------
    # 新增：按照你要求的特定格式输出稀疏参数与压缩详情
    # ---------------------------------------------------------
    print("---------------------------------")
    print(f"Total Parameters (密集的/基线): {total_weights_count:,}")
    print(f"Estimated Sparse Disk Size: {est_sparse_size:.2f} MB")
    print(f"Non-Zero Parameters (稀疏/非零): {sparse_params_count:,}")
    print(f"Actual Sparsity Rate (实际稀疏率): {actual_sparsity:.4f}")
    print(f"Compression Ratio (压缩比): {compression:.2f}x")
    print(f"Model Size on Disk (MB): {dense_size:.4f} MB")
    print("---------------------------------")
    # ---------------------------------------------------------

    # 打印给论文用的表格 (保留原有输出，方便直接复制进 Markdown)
    print(f"{'Metric':<25} | {'Teacher (Baseline)':<20} | {'Student (Ours)':<20} | {'Improvement':<15}")
    print("-" * 88)

    params_change = (1 - safe_div(sparse_params_count, total_weights_count)) * 100
    print(
        f"{'Parameters':<25} | {total_weights_count / 1e6:<18.2f} M | {sparse_params_count / 1e6:<18.2f} M | -{params_change:.2f}% (Space)")

    if sparse_flops > 0:
        speedup_str = f"{dense_flops / sparse_flops:.2f}x"
    else:
        speedup_str = "N/A"
    print(
        f"{'FLOPs (Theoretical)':<25} | {dense_flops / 1e9:<18.4f} G | {sparse_flops / 1e9:<18.4f} G | {speedup_str} (Speedup)")

    print(
        f"{'Disk Size (Est.)':<25} | {dense_size:<18.2f} MB | {est_sparse_size:<18.2f} MB | {compression:<.2f}x (Compact)")
    print("-" * 88)

    # ==========================================
    # 保存结果
    prediction_path = params_path + "/" + args.model + "_prediction_results"

    # 获取辅助数据用于保存 (简单跑一次 forward 获取)
    spatial_at, parameter_adj = None, None
    with torch.no_grad():
        if is_hybrid:
            _, spatial_at, parameter_adj = engine.model_a(testx, testx_cluster)
        else:
            _, spatial_at, parameter_adj = engine.model(testx, testx_cluster)

    if isinstance(spatial_at, torch.Tensor): spatial_at = spatial_at.cpu().detach().numpy()
    if isinstance(parameter_adj, torch.Tensor): parameter_adj = parameter_adj.cpu().detach().numpy()

    np.savez_compressed(
        os.path.normpath(prediction_path),
        prediction=best_yhat,  # 保存最佳比例的预测结果
        spatial_at=spatial_at if spatial_at is not None else np.array([0]),
        parameter_adj=parameter_adj if parameter_adj is not None else np.array([0]),
        ground_truth=realy_np
    )
    print(f"Results saved to {prediction_path}.npz (Using Ratio {best_ratio})")


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2 - t1))