import torch
import torch.nn as nn
import torch.optim as optim
from model import *
import util


# 将此代码添加到 engine.py 末尾

class trainer_Hybrid_Distill:
    """Jointly train a pruned Student and a dense Teacher."""

    def __init__(
        self,
        in_dim,
        in_dim_cluster,
        seq_length,
        num_nodes,
        cluster_nodes,
        nhid,
        dropout,
        lrate,
        wdecay,
        device,
        supports,
        supports_cluster,
        transmit,
        decay,
        beta=10.0,
        student_ratio=0.5,
        ab_no_ortho=False,
        ab_no_perturb=False,
        ab_no_kd=False,
        ab_no_macromicro=False,
    ):
        self.device = device
        self.student_ratio = float(student_ratio)
        self.beta = 0.0 if ab_no_kd else float(beta)

        common_model_args = dict(
            device=device,
            num_nodes=num_nodes,
            cluster_nodes=cluster_nodes,
            dropout=dropout,
            supports=supports,
            supports_cluster=supports_cluster,
            transmit=transmit,
            length=seq_length,
            in_dim=in_dim,
            in_dim_cluster=in_dim_cluster,
            out_dim=seq_length,
            residual_channels=nhid,
            dilation_channels=nhid,
            skip_channels=nhid * 8,
            end_channels=nhid * 16,
            ab_no_ortho=ab_no_ortho,
            ab_no_perturb=ab_no_perturb,
            ab_no_macromicro=ab_no_macromicro,
        )

        # Model A: sparse Student. The actual mask is attached during pruning.
        self.model_a = ESHGCN(**common_model_args).to(device)
        # Model B: dense Teacher.
        self.model_b = ESHGCN(**common_model_args).to(device)

        self.optimizer_a = optim.Adam(
            self.model_a.parameters(), lr=lrate, weight_decay=wdecay
        )
        self.optimizer_b = optim.Adam(
            self.model_b.parameters(), lr=lrate, weight_decay=wdecay
        )
        self.scheduler_a = optim.lr_scheduler.ExponentialLR(
            self.optimizer_a, gamma=decay
        )
        self.scheduler_b = optim.lr_scheduler.ExponentialLR(
            self.optimizer_b, gamma=decay
        )

        self.loss = util.masked_mae
        self.distill_loss = nn.MSELoss()
        self.clip = 5.0

    def train(self, input, input_cluster, real_val, real_val_cluster):
        self.model_a.train()
        self.model_b.train()
        self.optimizer_a.zero_grad(set_to_none=True)
        self.optimizer_b.zero_grad(set_to_none=True)

        out_a, _, _ = self.model_a(input, input_cluster)
        out_b, _, _ = self.model_b(input, input_cluster)

        out_a = out_a.transpose(1, 3)
        out_b = out_b.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)

        loss_task_a = self.loss(out_a, real, 0.0)
        loss_task_b = self.loss(out_b, real, 0.0)
        loss_consist = self.distill_loss(out_a, out_b.detach())

        # Teacher is supervised by ground truth; only Student receives KD.
        total_loss_a = loss_task_a + self.beta * loss_consist
        total_loss_b = loss_task_b

        total_loss_a.backward()
        total_loss_b.backward()

        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(
                self.model_a.parameters(), self.clip
            )
            torch.nn.utils.clip_grad_norm_(
                self.model_b.parameters(), self.clip
            )

        self.optimizer_a.step()
        self.optimizer_b.step()

        # Keep pruned entries exactly zero after every optimizer update.
        self.model_a.apply_masks()

        with torch.no_grad():
            avg_pred = (
                self.student_ratio * out_a
                + (1.0 - self.student_ratio) * out_b
            )
            mae = util.masked_mae(avg_pred, real, 0.0).item()
            mape = util.masked_mape(avg_pred, real, 0.0).item()
            rmse = util.masked_rmse(avg_pred, real, 0.0).item()

        return total_loss_a.item(), mae, mape, rmse

    def eval(self, input, input_cluster, real_val, real_val_cluster):
        self.model_a.eval()
        self.model_b.eval()

        with torch.no_grad():
            out_a, _, _ = self.model_a(input, input_cluster)
            out_b, _, _ = self.model_b(input, input_cluster)

            out_a = out_a.transpose(1, 3)
            out_b = out_b.transpose(1, 3)
            real = torch.unsqueeze(real_val, dim=1)

            predict = (
                self.student_ratio * out_a
                + (1.0 - self.student_ratio) * out_b
            )

            loss = self.loss(predict, real, 0.0)
            mae = util.masked_mae(predict, real, 0.0).item()
            mape = util.masked_mape(predict, real, 0.0).item()
            rmse = util.masked_rmse(predict, real, 0.0).item()

        return loss.item(), mae, mape, rmse

class trainer1():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = gwnet(device, num_nodes, dropout, supports=supports,
                           in_dim=in_dim, out_dim=seq_length,
                           residual_channels=nhid, dilation_channels=nhid,
                           skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer2():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = ASTGCN_Recent(device, num_nodes, dropout, supports=supports,
                                   in_dim=in_dim, out_dim=seq_length,
                                   residual_channels=nhid, dilation_channels=nhid,
                                   skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer3():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = GRCN(device, num_nodes, dropout, supports=supports,
                          in_dim=in_dim, out_dim=seq_length,
                          residual_channels=nhid, dilation_channels=nhid,
                          skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer4():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = Gated_STGCN(device, num_nodes, dropout, supports=supports,
                                 in_dim=in_dim, out_dim=seq_length,
                                 residual_channels=nhid, dilation_channels=nhid,
                                 skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer5():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = H_GCN_wh(device, num_nodes, dropout, supports=supports,
                              in_dim=in_dim, out_dim=seq_length,
                              residual_channels=nhid, dilation_channels=nhid,
                              skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer6():
    def __init__(self, in_dim, in_dim_cluster, seq_length, num_nodes, cluster_nodes, nhid, dropout, lrate, wdecay,
                 device, supports, supports_cluster, transmit, decay):
        self.model = H_GCN_wdf(device, num_nodes, cluster_nodes, dropout, supports=supports,
                               supports_cluster=supports_cluster,
                               in_dim=in_dim, in_dim_cluster=in_dim_cluster, out_dim=seq_length, transmit=transmit,
                               residual_channels=nhid, dilation_channels=nhid,
                               skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5
        self.supports = supports
        self.num_nodes = num_nodes

    def train(self, input, input_cluster, real_val, real_val_cluster):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, output_cluster, tran2 = self.model(input, input_cluster)
        output = output.transpose(1, 3)
        # output_cluster = output_cluster.transpose(1,3)
        # output = [batch_size,1,num_nodes,12]
        real = torch.unsqueeze(real_val, dim=1)
        # real_cluster = real_val_cluster[:,1,:,:]
        # real_cluster = torch.unsqueeze(real_cluster,dim=1)
        predict = output

        loss = self.loss(predict, real, 0.0)  # +energy
        # loss1 =self.loss(output_cluster, real_cluster,0.0)
        # print(loss)
        (loss).backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, input_cluster, real_val, real_val_cluster):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input, input_cluster)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer7():
    def __init__(self, in_dim, in_dim_cluster, seq_length, num_nodes, cluster_nodes, nhid, dropout, lrate, wdecay,
                 device, supports, supports_cluster, transmit, decay):
        self.model = H_GCN(device, num_nodes, cluster_nodes, dropout, supports=supports,
                           supports_cluster=supports_cluster,
                           in_dim=in_dim, in_dim_cluster=in_dim_cluster, out_dim=seq_length, transmit=transmit,
                           residual_channels=nhid, dilation_channels=nhid,
                           skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5
        self.supports = supports
        self.num_nodes = num_nodes

    def train(self, input, input_cluster, real_val, real_val_cluster):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, output_cluster, tran2 = self.model(input, input_cluster)
        output = output.transpose(1, 3)
        # output_cluster = output_cluster.transpose(1,3)
        # output = [batch_size,1,num_nodes,12]
        real = torch.unsqueeze(real_val, dim=1)
        # real_cluster = real_val_cluster[:,1,:,:]
        # real_cluster = torch.unsqueeze(real_cluster,dim=1)
        predict = output

        loss = self.loss(predict, real, 0.0)  # +energy
        # loss1 =self.loss(output_cluster, real_cluster,0.0)
        # print(loss)
        (loss).backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, input_cluster, real_val, real_val_cluster):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input, input_cluster)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer8():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = OGCRNN(device, num_nodes, dropout, supports=supports,
                            in_dim=in_dim, out_dim=seq_length,
                            residual_channels=nhid, dilation_channels=nhid,
                            skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer9():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = OTSGGCN(device, num_nodes, dropout, supports=supports,
                             in_dim=in_dim, out_dim=seq_length,
                             residual_channels=nhid, dilation_channels=nhid,
                             skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer10():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = LSTM(device, num_nodes, dropout, supports=supports,
                          in_dim=in_dim, out_dim=seq_length,
                          residual_channels=nhid, dilation_channels=nhid,
                          skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,1,num_nodes,12]

        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer11():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = GRU(device, num_nodes, dropout, supports=supports,
                         in_dim=in_dim, out_dim=seq_length,
                         residual_channels=nhid, dilation_channels=nhid,
                         skip_channels=nhid * 8, end_channels=nhid * 16)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae

        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output

        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        # input = nn.functional.pad(input,(1,0,0,0))
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        # output = [batch_size,12,num_nodes,1]
        real = torch.unsqueeze(real_val, dim=1)

        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer12():
    def __init__(self, in_dim, in_dim_cluster, seq_length, num_nodes, cluster_nodes, nhid, dropout, lrate, wdecay,
                 device, supports, supports_cluster, transmit, decay,
                 ab_no_ortho=False, ab_no_perturb=False, ab_no_macromicro=False):

        print(f"✅ ENGINE DEBUG: in_dim_cluster received: {in_dim_cluster}")  # 再次确认

        # 【核心修改】全部改成 key=value 的形式，杜绝位置错误
        self.model = ESHGCN(
            device=device,
            num_nodes=num_nodes,
            cluster_nodes=cluster_nodes,
            dropout=dropout,
            supports=supports,
            supports_cluster=supports_cluster,
            transmit=transmit,
            length=seq_length,
            in_dim=in_dim,
            in_dim_cluster=in_dim_cluster,  # 👈 强制指定给这个名字！
            out_dim=seq_length,
            residual_channels=nhid,
            dilation_channels=nhid,
            skip_channels=nhid * 8,
            end_channels=nhid * 16,
            ab_no_ortho=ab_no_ortho,
            ab_no_perturb=ab_no_perturb,
            ab_no_macromicro=ab_no_macromicro,
        )

        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae
        self.clip = 5

    def train(self, input, input_cluster, real_val, real_val_cluster):
        self.model.train()
        self.optimizer.zero_grad()
        output, _, _ = self.model(input, input_cluster)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        if hasattr(self.model, "apply_masks"):
            self.model.apply_masks()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def enforce_sparsity(self, target_sparsity_rate):
        """
        根据目标稀疏率，强制将权重中小于阈值的参数设置为零，实现精确剪枝。
        """
        all_weights = []

        # 1. 收集所有可剪枝参数的绝对值
        for name, param in self.model.named_parameters():
            if 'bias' not in name and param.requires_grad:
                all_weights.append(param.data.abs().flatten())

        if not all_weights:
            print("Warning: No trainable weights found for pruning.")
            return

        all_weights = torch.cat(all_weights)
        total_weights_num = all_weights.numel()

        # 2. 计算需要剪掉的参数数量
        prune_num = int(target_sparsity_rate * total_weights_num)

        # 如果目标稀疏率为 0，则无需剪枝
        if prune_num == 0:
            return

        # 3. 找到第 prune_num 小的绝对值作为剪枝阈值
        # 使用 torch.topk 找到第 k 小的值 (k = prune_num)
        # k-th smallest value will be at index (prune_num - 1)
        # since we are finding the smallest values
        threshold = torch.topk(all_weights,
                               prune_num,
                               largest=False).values[-1]

        # 4. 应用剪枝：将小于阈值的权重设置为零
        zero_count = 0
        for name, param in self.model.named_parameters():
            if 'bias' not in name and param.requires_grad:
                # 创建一个掩码，小于阈值的部分设置为 0
                mask = param.data.abs().ge(threshold)
                # 应用掩码
                param.data.mul_(mask.float())
                zero_count += (param.numel() - torch.count_nonzero(param.data).item())

        actual_sparsity = zero_count / total_weights_num
        print(f"Enforced Sparsity: Target {target_sparsity_rate:.4f}, Actual {actual_sparsity:.4f}")

    def eval(self, input, input_cluster, real_val, real_val_cluster):
        self.model.eval()
        with torch.no_grad():
            output, _, _ = self.model(input, input_cluster)
            output = output.transpose(1, 3)
            real = torch.unsqueeze(real_val, dim=1)
            predict = output
            loss = self.loss(predict, real, 0.0)
            mae = util.masked_mae(predict, real, 0.0).item()
            mape = util.masked_mape(predict, real, 0.0).item()
            rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer_GMAN():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = GMAN(device, num_nodes, dropout, supports=supports,
                          in_dim=in_dim, out_dim=seq_length,
                          residual_channels=nhid)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae
        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer_WaveNet():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        # 纯 WaveNet 不使用图结构，supports 仅为保持接口一致
        self.model = WaveNet(device, num_nodes, dropout, supports=supports,
                             in_dim=in_dim, out_dim=seq_length,
                             residual_channels=nhid)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae
        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer_GAN():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = STGAN_Generator(device, num_nodes, in_dim, seq_length, nhid, supports)
        self.discriminator = STGAN_Discriminator(num_nodes, seq_length)

        self.model.to(device)
        self.discriminator.to(device)

        self.optimizer_G = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.optimizer_D = optim.Adam(self.discriminator.parameters(), lr=lrate, weight_decay=wdecay)

        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer_G, decay)

        self.criterion = nn.BCELoss()
        self.mae_loss = util.masked_mae
        self.clip = 5
        self.device = device

    def train(self, input, real_val):
        self.model.train()
        self.discriminator.train()

        # 数据格式化
        real = torch.unsqueeze(real_val, dim=1)  # [B, 1, N, 12]
        real = real.transpose(1, 3)  # [B, 12, N, 1]
        batch_size = input.shape[0]

        valid = torch.ones(batch_size, 1).to(self.device)
        fake_label = torch.zeros(batch_size, 1).to(self.device)

        # -----------------
        #  训练生成器 (Generator)
        # -----------------
        self.optimizer_G.zero_grad()

        fake_pred, _, _ = self.model(input)  # [B, 12, N, 1]

        # 对抗损失
        validity = self.discriminator(fake_pred)
        g_loss_adv = self.criterion(validity, valid)

        # 重建损失 (MAE)
        g_loss_rec = self.mae_loss(fake_pred, real, 0.0)

        # 总生成器损失 (通常重建损失权重较大)
        g_loss = 0.01 * g_loss_adv + g_loss_rec

        g_loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer_G.step()

        # ---------------------
        #  训练判别器 (Discriminator)
        # ---------------------
        self.optimizer_D.zero_grad()

        # 真实样本损失
        real_pred = self.discriminator(real.detach())
        d_real_loss = self.criterion(real_pred, valid)

        # 生成样本损失
        fake_pred_d = self.discriminator(fake_pred.detach())
        d_fake_loss = self.criterion(fake_pred_d, fake_label)

        d_loss = (d_real_loss + d_fake_loss) / 2
        d_loss.backward()
        self.optimizer_D.step()

        # 计算指标
        mae = util.masked_mae(fake_pred, real, 0.0).item()
        mape = util.masked_mape(fake_pred, real, 0.0).item()
        rmse = util.masked_rmse(fake_pred, real, 0.0).item()

        # 返回生成器损失以便记录
        return g_loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        fake_pred, _, _ = self.model(input)
        real = torch.unsqueeze(real_val, dim=1).transpose(1, 3)

        loss = self.mae_loss(fake_pred, real, 0.0)
        mae = util.masked_mae(fake_pred, real, 0.0).item()
        mape = util.masked_mape(fake_pred, real, 0.0).item()
        rmse = util.masked_rmse(fake_pred, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer_STGMamba():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = STG_Mamba(device, num_nodes, dropout, supports=supports,
                               in_dim=in_dim, out_dim=seq_length,
                               residual_channels=nhid)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae
        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse


class trainer_TimeMixer():
    def __init__(self, in_dim, seq_length, num_nodes, nhid, dropout, lrate, wdecay, device, supports, decay):
        self.model = TimeMixer(device, num_nodes, dropout, supports=supports,
                               in_dim=in_dim, out_dim=seq_length,
                               residual_channels=nhid)
        self.model.to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.scheduler = optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        self.loss = util.masked_mae
        self.clip = 5

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse

    def eval(self, input, real_val):
        self.model.eval()
        output, _, _ = self.model(input)
        output = output.transpose(1, 3)
        real = torch.unsqueeze(real_val, dim=1)
        predict = output
        loss = self.loss(predict, real, 0.0)
        mae = util.masked_mae(predict, real, 0.0).item()
        mape = util.masked_mape(predict, real, 0.0).item()
        rmse = util.masked_rmse(predict, real, 0.0).item()
        return loss.item(), mae, mape, rmse