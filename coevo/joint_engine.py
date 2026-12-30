import torch
import torch.nn as nn
import torch.optim as optim
from model import ESHGCN
import util


def weighted_mae(pred, target, weights):
    """Last axis is forecast time. Normalize by valid weight mass."""
    if pred.shape != target.shape or target.shape[-1] != len(weights):
        raise ValueError(f"Expected matching [..., H] shapes: {pred.shape}, {target.shape}")
    valid = (target != 0) & torch.isfinite(target)
    residual = torch.where(valid, pred - target, 0.0)
    return (residual.abs() * weights).sum() / (valid * weights).sum().clamp_min(1.0)


class Stopper:
    def __init__(self, patience, delta):
        self.patience, self.delta = patience, delta
        self.reference, self.wait = float("inf"), 0

    def update(self, mae):
        if mae < self.reference - self.delta:
            self.reference, self.wait = mae, 0
        else:
            self.wait += 1
        return self.patience > 0 and self.wait >= self.patience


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
        horizon_lambda=1.0,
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

        self.weights = torch.linspace(1., 1. + horizon_lambda, seq_length, device=device)
        self.horizon_lambda = horizon_lambda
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

        if self.horizon_lambda == 0:
            loss_task_a = self.loss(out_a, real, 0.0)
            loss_task_b = self.loss(out_b, real, 0.0)
        else:
            loss_task_a = weighted_mae(out_a, real, self.weights)
            loss_task_b = weighted_mae(out_b, real, self.weights)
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

