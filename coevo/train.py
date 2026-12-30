# -*- coding: utf-8 -*-
"""
CoEvo-MCGCN training entry point.

Key evaluation rule:
    Train on train split -> choose epoch and ensemble ratio on validation split
    -> freeze both choices -> evaluate on test split once.

The checkpoint stores model weights, pruning masks, selected ensemble ratio,
validation metrics, and the configuration required by the final pipeline.
"""

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch

import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
import util
from coevo.joint_engine import trainer_Hybrid_Distill, Stopper


# ---------------------------------------------------------------------
# Reproducibility and tensor helpers
# ---------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def as_model_input(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device).transpose(1, 3)


def model_output_to_numpy(output):
    # ESHGCN returns [B, Horizon, Nodes, 1].
    # transpose -> [B, 1, Nodes, Horizon], squeeze only channel axis.
    return output.transpose(1, 3).squeeze(1).detach().cpu().numpy()


def target_to_numpy(y, device):
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    target = target.transpose(1, 3)[:, 0, :, :]
    return target.detach().cpu().numpy()


# ---------------------------------------------------------------------
# Validation and test prediction helpers
# ---------------------------------------------------------------------
@torch.no_grad()
def collect_model_predictions(model, loader, device, expected_samples=None):
    model.eval()
    predictions = []
    targets = []

    for x, y, x_cluster, _ in loader.get_iterator():
        model_x = as_model_input(x, device)
        model_x_cluster = as_model_input(x_cluster, device)

        output, _, _ = model(model_x, model_x_cluster)
        predictions.append(model_output_to_numpy(output))
        targets.append(target_to_numpy(y, device))

    if not predictions:
        raise RuntimeError("The requested data loader contains no batches.")

    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets, axis=0)

    if expected_samples is not None:
        prediction = prediction[:expected_samples]
        target = target[:expected_samples]

    return prediction, target


@torch.no_grad()
def collect_hybrid_predictions(model_a, model_b, loader, device,
                                expected_samples=None):
    model_a.eval()
    model_b.eval()
    predictions_a = []
    predictions_b = []
    targets = []

    for x, y, x_cluster, _ in loader.get_iterator():
        model_x = as_model_input(x, device)
        model_x_cluster = as_model_input(x_cluster, device)

        output_a, _, _ = model_a(model_x, model_x_cluster)
        output_b, _, _ = model_b(model_x, model_x_cluster)

        predictions_a.append(model_output_to_numpy(output_a))
        predictions_b.append(model_output_to_numpy(output_b))
        targets.append(target_to_numpy(y, device))

    if not predictions_a:
        raise RuntimeError("The requested data loader contains no batches.")

    prediction_a = np.concatenate(predictions_a, axis=0)
    prediction_b = np.concatenate(predictions_b, axis=0)
    target = np.concatenate(targets, axis=0)

    if expected_samples is not None:
        prediction_a = prediction_a[:expected_samples]
        prediction_b = prediction_b[:expected_samples]
        target = target[:expected_samples]

    return prediction_a, prediction_b, target


def average_metrics(prediction, target):
    """Average MAE/MAPE/RMSE over all forecasting horizons."""
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"{prediction.shape} vs {target.shape}"
        )

    horizon_metrics = []
    for horizon in range(prediction.shape[2]):
        horizon_metrics.append(
            util.metric(prediction[:, :, horizon], target[:, :, horizon])
        )

    return np.nanmean(np.asarray(horizon_metrics, dtype=np.float64), axis=0)


def select_ensemble_ratio_on_validation(prediction_a, prediction_b, target):
    """Select the Student weight using validation data only."""
    best_ratio = 0.5
    best_metrics = None
    best_prediction = None
    best_mae = float("inf")

    ratios = [round(i / 10.0, 1) for i in range(11)]
    print("\nValidation-only Student/Teacher ratio search")
    print(f"{'Student':>10} {'Teacher':>10} {'Val MAE':>12}")

    for ratio in ratios:
        prediction = (
            ratio * prediction_a + (1.0 - ratio) * prediction_b
        )
        metrics = average_metrics(prediction, target)
        mae = float(metrics[0])

        print(
            f"{ratio:>10.1f} {1.0-ratio:>10.1f} {mae:>12.6f}"
        )

        if np.isfinite(mae) and mae < best_mae:
            best_mae = mae
            best_ratio = ratio
            best_metrics = metrics
            best_prediction = prediction

    if best_metrics is None:
        raise RuntimeError(
            "All validation ensemble ratios produced invalid MAE values."
        )

    return best_ratio, best_metrics, best_prediction


# ---------------------------------------------------------------------
# Checkpoint helpers: state_dict alone does not contain model.mask.
# ---------------------------------------------------------------------
def serialize_model(model):
    if hasattr(model, "apply_masks"):
        model.apply_masks()
    state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    mask = getattr(model, "mask", None)
    if mask:
        mask_state = {
            key: value.detach().cpu().clone()
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value).cpu().clone()
            for key, value in mask.items()
        }
    else:
        mask_state = None

    return {"state_dict": state, "mask": mask_state}


def restore_model(model, payload, device):
    # Compatibility with a plain state_dict, although new checkpoints use
    # the explicit {"state_dict": ..., "mask": ...} structure.
    if isinstance(payload, dict) and "state_dict" in payload:
        model.load_state_dict(payload["state_dict"])
        mask_state = payload.get("mask")
    else:
        model.load_state_dict(payload)
        mask_state = None

    if mask_state:
        parameter_map = dict(model.named_parameters())
        restored_mask = {}
        for name, mask in mask_state.items():
            if name not in parameter_map:
                continue
            parameter = parameter_map[name]
            restored_mask[name] = torch.as_tensor(
                mask, device=parameter.device, dtype=parameter.dtype
            )
        model.mask = restored_mask
        if hasattr(model, "apply_masks"):
            model.apply_masks()
    else:
        model.mask = None


def torch_load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # PyTorch versions before the weights_only argument.
        return torch.load(path, map_location=device)


# ---------------------------------------------------------------------
# Model statistics
# ---------------------------------------------------------------------
def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def count_pruned_parameters(model):
    """Return (nonzero masked weights, total masked weights)."""
    masks = getattr(model, "mask", None)
    if not masks:
        return 0, 0

    parameter_map = dict(model.named_parameters())
    nonzero_count = 0
    total_count = 0

    for name, mask in masks.items():
        parameter = parameter_map.get(name)
        if parameter is None:
            continue
        total_count += int(mask.numel())
        nonzero_count += int(torch.count_nonzero(parameter.detach()).item())

    return nonzero_count, total_count


def serialized_state_dict_size(model, temp_path):
    if hasattr(model, "apply_masks"):
        model.apply_masks()
    torch.save(model.state_dict(), temp_path)
    size_mb = os.path.getsize(temp_path) / (1024.0 * 1024.0)
    os.remove(temp_path)
    return size_mb


def profile_model_macs(model, input_node, input_cluster):
    try:
        from thop import profile
        model.eval()
        with torch.no_grad():
            macs, params = profile(
                model, inputs=(input_node, input_cluster), verbose=False
            )
        return float(macs), float(params)
    except ImportError:
        print("THOP is not installed; MACs/FLOPs will be reported as N/A.")
        return None, None
    except Exception as exc:
        print(f"THOP profiling failed: {exc}")
        return None, None


# ---------------------------------------------------------------------
# Argument configuration
# ---------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Train and evaluate CoEvo-MCGCN without test-set tuning."
)
parser.add_argument("--device", type=str, default="cuda:0")
parser.add_argument("--data", type=str, default="data/JiNan_City")
parser.add_argument("--adjdata", type=str,
                    default="data/JiNan_City/adj_mat.pkl")
parser.add_argument("--adjdatacluster", type=str,
                    default="data/JiNan_City/adj_mat_cluster.pkl")
parser.add_argument("--transmit", type=str,
                    default="data/JiNan_City/transmit.csv")
parser.add_argument("--adjtype", type=str, default="doubletransition")
parser.add_argument("--seq_length", type=int, default=12)
parser.add_argument("--nhid", type=int, default=64)
parser.add_argument("--in_dim", type=int, default=1)
parser.add_argument("--in_dim_cluster", type=int, default=2)
parser.add_argument("--num_nodes", type=int, default=561)
parser.add_argument("--cluster_nodes", type=int, default=20)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--learning_rate", type=float, default=0.001)
parser.add_argument("--dropout", type=float, default=0.3)
parser.add_argument("--weight_decay", type=float, default=0.0002)
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--print_every", type=int, default=50)
parser.set_defaults(force=False)
parser.add_argument("--save", type=str, default=None)
parser.add_argument("--expid", type=int, default=1)
parser.add_argument(
    "--model", type=str, default="Distill_ESHGCN",
    choices=["H_GCN", "ESHGCN", "Distill_ESHGCN"]
)
parser.add_argument("--decay", type=float, default=0.90)
parser.add_argument("--total_epoch", type=int, default=5)
parser.add_argument("--fix_mask_epochs", type=int, default=5)
parser.add_argument("--pruning_percent_wei", type=float, default=0.4)
parser.add_argument("--lr_a", type=float, default=0.0001)
parser.add_argument("--T", type=int, default=2)
parser.add_argument("--K", type=int, default=1)
# The previous trainer hard-coded beta=10.0; this default preserves that
# effective setting while making the command-line value genuinely effective.
parser.add_argument("--beta", type=float, default=10.0)
parser.add_argument("--num_sample", type=int, default=20)
parser.add_argument("--rate", type=float, default=0.1)
parser.add_argument("--student_ratio", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=1)

# Ablation switches are passed to ESHGCN / the hybrid trainer.
parser.add_argument("--ab_no_ortho", action="store_true")
parser.add_argument("--ab_no_pruning", action="store_true")
parser.add_argument("--ab_no_perturb", action="store_true")
parser.add_argument("--ab_no_kd", action="store_true")
parser.add_argument("--ab_no_macromicro", action="store_true")

parser.add_argument("--horizon_lambda", type=float, default=1.0)
parser.add_argument("--scheduler", choices=["plateau","exp"], default="plateau")
parser.add_argument("--lr_patience", type=int, default=3)
parser.add_argument("--lr_factor", type=float, default=0.5)
parser.add_argument("--min_lr", type=float, default=1e-6)
parser.add_argument("--min_delta", type=float, default=1e-4)
parser.add_argument("--patience", type=int, default=12, help="0 disables early stopping")
parser.add_argument("--val_only", action="store_true", help="Skip final test")
parser.add_argument("--self_check", action="store_true")
parser.add_argument("--eval_checkpoint", help="Trusted joint best_checkpoint.pt, skip training")
args = parser.parse_args()
if args.eval_checkpoint:
    if args.val_only or args.self_check:
        parser.error("Evaluation and validation-only/self-check are mutually exclusive")
    source = (ROOT / args.eval_checkpoint).resolve()
    config = torch_load_checkpoint(str(source), "cpu")["config"].copy()
    if "horizon_lambda" not in config:
        parser.error("Expected a joint checkpoint")
    config.update(device=args.device, eval_checkpoint=str(source), val_only=False,
                  self_check=False, save=str(source.parent / f"test_{time.time_ns()}"))
    args = argparse.Namespace(**config)
if not (0 <= args.horizon_lambda < float("inf") and 0 < args.lr_factor < 1
        and 0 <= args.min_lr <= args.learning_rate and args.lr_patience >= 0
        and args.patience >= 0 and 0 <= args.min_delta < float("inf")
        and args.epochs > 0 and args.batch_size > 0):
    parser.error("Invalid training optimization parameters")
if args.save is None:
    args.save = str(ROOT / "outputs" / "training" / Path(args.data).name /
                    f"{args.model}_{args.scheduler}_w{args.horizon_lambda:g}_seed{args.seed}_{time.time_ns()}")



# ---------------------------------------------------------------------
# Main training workflow
# ---------------------------------------------------------------------
def main():
    os.chdir(ROOT)
    if args.self_check:
        from coevo.joint_engine import weighted_mae
        p = torch.tensor([[[[1., 3., 6.]]]], requires_grad=True)
        y = torch.tensor([[[[0., 2., 3.]]]])
        loss = weighted_mae(p, y, torch.tensor([1., 1.5, 2.]))
        torch.testing.assert_close(loss, torch.tensor(7.5 / 3.5))
        loss.backward()
        torch.testing.assert_close(p.grad, torch.tensor([[[[0., 1.5/3.5, 2./3.5]]]]))
        opt = torch.optim.Adam([p], lr=0.001)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=0.5)
        for score in [1., 1., 1.]:
            sch.step(score)
        assert opt.param_groups[0]["lr"] == 0.0005
        stop = Stopper(2, 0.0001)
        assert [stop.update(v) for v in [1., 1., 0.9, 0.9, 0.9]] == [False]*4+[True]
        print("TRAINING_CHECK_OK")
        return
    set_seed(args.seed)

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False. "
                "Use --device cpu or configure CUDA."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only "
                f"{torch.cuda.device_count()} CUDA device(s) are available."
            )

    sensor_ids, _, adj_mx = util.load_adj(args.adjdata, args.adjtype)
    cluster_ids, _, adj_mx_cluster = util.load_adj(
        args.adjdatacluster, args.adjtype
    )
    dataloader = util.load_dataset_cluster(
        args.data, args.batch_size, args.batch_size, args.batch_size
    )

    supports = [
        torch.as_tensor(matrix, dtype=torch.float32, device=device)
        for matrix in adj_mx
    ]
    supports_cluster = [
        torch.as_tensor(matrix, dtype=torch.float32, device=device)
        for matrix in adj_mx_cluster
    ]
    transmit_array = np.asarray(
        np.loadtxt(args.transmit, delimiter=","), dtype=np.float32
    )
    transmit = torch.as_tensor(
        transmit_array, dtype=torch.float32, device=device
    )

    if supports and supports[0].shape[0] != args.num_nodes:
        raise ValueError(
            f"num_nodes={args.num_nodes}, but adjacency has "
            f"{supports[0].shape[0]} nodes."
        )
    if supports_cluster and supports_cluster[0].shape[0] != args.cluster_nodes:
        raise ValueError(
            f"cluster_nodes={args.cluster_nodes}, but cluster adjacency has "
            f"{supports_cluster[0].shape[0]} nodes."
        )

    print("Experiment configuration:")
    print(json.dumps(vars(args), ensure_ascii=False, indent=2))

    is_hybrid = args.model == "Distill_ESHGCN"

    if not is_hybrid:
        from engine import trainer7, trainer12
        print("Non-hybrid baseline: original loss, no horizon weighting.")
    if args.model == "H_GCN":
        engine = trainer7(
            args.in_dim, args.in_dim_cluster, args.seq_length,
            args.num_nodes, args.cluster_nodes, args.nhid, args.dropout,
            args.learning_rate, args.weight_decay, device,
            supports, supports_cluster, transmit, args.decay
        )
    elif args.model == "Distill_ESHGCN":
        engine = trainer_Hybrid_Distill(
            args.in_dim, args.in_dim_cluster, args.seq_length,
            args.num_nodes, args.cluster_nodes, args.nhid, args.dropout,
            args.learning_rate, args.weight_decay, device,
            supports, supports_cluster, transmit, args.decay,
            horizon_lambda=args.horizon_lambda,
            beta=args.beta,
            student_ratio=args.student_ratio,
            ab_no_ortho=args.ab_no_ortho,
            ab_no_perturb=args.ab_no_perturb,
            ab_no_kd=args.ab_no_kd,
            ab_no_macromicro=args.ab_no_macromicro,
        )
        print(
            f"Hybrid mode: beta={engine.beta}, "
            f"initial Student ratio={args.student_ratio:.1f}"
        )
    else:
        engine = trainer12(
            args.in_dim, args.in_dim_cluster, args.seq_length,
            args.num_nodes, args.cluster_nodes, args.nhid, args.dropout,
            args.learning_rate, args.weight_decay, device,
            supports, supports_cluster, transmit, args.decay,
            ab_no_ortho=args.ab_no_ortho,
            ab_no_perturb=args.ab_no_perturb,
            ab_no_macromicro=args.ab_no_macromicro,
        )

    optimizers = [engine.optimizer_a, engine.optimizer_b] if is_hybrid else [engine.optimizer]
    if args.scheduler == "plateau":
        schedulers = [torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="min", factor=args.lr_factor, patience=args.lr_patience,
            threshold=args.min_delta, threshold_mode="abs", min_lr=args.min_lr
        ) for opt in optimizers]
    else:
        schedulers = [engine.scheduler_a, engine.scheduler_b] if is_hybrid else [engine.scheduler]
    stopper = Stopper(args.patience, args.min_delta)
    params_path = os.path.join(args.save, args.model)
    os.makedirs(params_path, exist_ok=False)
    print("Training output:", params_path, flush=True)

    # ---------------------------------------------------------------
    if args.eval_checkpoint:
        best_checkpoint_path = args.eval_checkpoint
    else:
        # Pruning phase: only Student (hybrid) or standalone ESHGCN.
        # ---------------------------------------------------------------
        if is_hybrid:
            target_prune_model = engine.model_a
        elif args.model == "ESHGCN":
            target_prune_model = engine.model
        else:
            target_prune_model = None

        if target_prune_model is not None:
            if args.ab_no_pruning:
                print("\nAblation enabled: pruning is skipped.")
                target_prune_model.mask = None
            else:
                print("\n=== Gradient-saliency pruning ===")
                mask, rewind_state = target_prune_model.get_mask(
                    dataloader["train_loader_cluster"],
                    vars(args),
                    args.seed,
                )

                if mask is None:
                    print("Warning: mask generation failed; model remains unpruned.")
                    target_prune_model.mask = None
                else:
                    target_prune_model.load_state_dict(rewind_state)
                    target_prune_model.mask = mask
                    target_prune_model.apply_masks()

                    val_loss_after_mask = target_prune_model.fix_mask(
                        dataloader["train_loader_cluster"],
                        dataloader["val_loader_cluster"],
                        vars(args),
                        args.seed,
                        None,
                    )
                    nonzero, total = count_pruned_parameters(target_prune_model)
                    sparsity = (
                        1.0 - nonzero / total if total > 0 else 0.0
                    )
                    print(
                        f"Masked fine-tuning best validation MSE: "
                        f"{val_loss_after_mask:.6f}"
                    )
                    print(
                        f"Actual layer-wise masked-weight sparsity: "
                        f"{sparsity * 100:.2f}% ({total - nonzero}/{total})"
                    )

        if is_hybrid:
            print("Teacher model remains dense; only Student is pruned.")

        # ---------------------------------------------------------------
        # Training and validation-based checkpoint selection.
        # ---------------------------------------------------------------
        best_val_mae = float("inf")
        best_epoch = None
        best_ratio = float(args.student_ratio) if is_hybrid else None
        best_checkpoint_path = os.path.join(params_path, "best_checkpoint.pt")
        history = []

        n_val_samples = len(dataloader["y_val"])

        print("\n=== Training ===")
        for epoch in range(1, args.epochs + 1):
            rates = [opt.param_groups[0]["lr"] for opt in optimizers]
            epoch_start = time.perf_counter()
            dataloader["train_loader_cluster"].shuffle()

            train_metrics = []
            for x, y, x_cluster, y_cluster in (
                dataloader["train_loader_cluster"].get_iterator()
            ):
                trainx = as_model_input(x, device)
                trainy = as_model_input(y, device)
                trainx_cluster = as_model_input(x_cluster, device)
                trainy_cluster = as_model_input(y_cluster, device)

                metrics = engine.train(
                    trainx,
                    trainx_cluster,
                    trainy[:, 0, :, :],
                    trainy_cluster,
                )
                train_metrics.append(metrics)

            if not train_metrics:
                raise RuntimeError("Training loader contains no batches.")

            train_metrics = np.asarray(train_metrics, dtype=np.float64)
            train_mean = np.nanmean(train_metrics, axis=0)

            # Validation predictions are collected separately for each model.
            # The test set is not accessed during model/ratio selection.
            if is_hybrid:
                val_a, val_b, val_target = collect_hybrid_predictions(
                    engine.model_a,
                    engine.model_b,
                    dataloader["val_loader_cluster"],
                    device,
                    expected_samples=n_val_samples,
                )
                epoch_ratio, val_metrics, _ = (
                    select_ensemble_ratio_on_validation(
                        val_a, val_b, val_target
                    )
                )
                engine.student_ratio = epoch_ratio
            else:
                val_prediction, val_target = collect_model_predictions(
                    engine.model,
                    dataloader["val_loader_cluster"],
                    device,
                    expected_samples=n_val_samples,
                )
                val_metrics = average_metrics(val_prediction, val_target)
                epoch_ratio = None

            val_mae = float(val_metrics[0])
            val_mape = float(val_metrics[1])
            val_rmse = float(val_metrics[2])
            epoch_seconds = time.perf_counter() - epoch_start

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"LR {rates[0]:.3g} | Train Loss {train_mean[0]:.6f} | "
                f"Train MAE {train_mean[1]:.6f} | "
                f"Val MAE {val_mae:.6f} | "
                f"Val MAPE {val_mape:.6f} | "
                f"Val RMSE {val_rmse:.6f} | "
                f"Time {epoch_seconds:.2f}s"
                + (
                    f" | Student ratio {epoch_ratio:.1f}"
                    if is_hybrid else ""
                ),
                flush=True,
            )

            if not np.isfinite(val_mae) or not np.isfinite(train_mean[0]):
                raise FloatingPointError("Non-finite validation MAE or training loss")
            history.append({
                "learning_rates": rates,
                "epoch": epoch,
                "train_loss": float(train_mean[0]),
                "train_mae": float(train_mean[1]),
                "train_mape": float(train_mean[2]),
                "train_rmse": float(train_mean[3]),
                "val_mae": val_mae,
                "val_mape": val_mape,
                "val_rmse": val_rmse,
                "student_ratio": epoch_ratio,
                "epoch_seconds": epoch_seconds,
            })

            # Save a single complete best checkpoint, including the Python mask.
            if np.isfinite(val_mae) and val_mae < best_val_mae:
                best_val_mae = val_mae
                best_epoch = epoch
                best_ratio = epoch_ratio

                checkpoint = {
                    "format_version": 2,
                    "model_type": args.model,
                    "epoch": best_epoch,
                    "val_mae": best_val_mae,
                    "val_metrics": {
                        "mae": val_mae,
                        "mape": val_mape,
                        "rmse": val_rmse,
                    },
                    "student_ratio": best_ratio,
                    "config": vars(args).copy(),
                }

                if is_hybrid:
                    checkpoint["model_a"] = serialize_model(engine.model_a)
                    checkpoint["model_b"] = serialize_model(engine.model_b)
                else:
                    checkpoint["model"] = serialize_model(engine.model)

                temporary_path = best_checkpoint_path + ".tmp"
                torch.save(checkpoint, temporary_path)
                os.replace(temporary_path, best_checkpoint_path)
                print(
                    f"Saved new best checkpoint: epoch={best_epoch}, "
                    f"validation MAE={best_val_mae:.6f}"
                )

            for sch in schedulers:
                if args.scheduler == "plateau":
                    sch.step(val_mae)
                else:
                    sch.step()
            stop = stopper.update(val_mae)
            next_rates = [opt.param_groups[0]["lr"] for opt in optimizers]
            history[-1].update(next_lr=next_rates, wait=stopper.wait)
            path = os.path.join(params_path, "training_history.json")
            with open(path + ".tmp", "w", encoding="utf8") as f:
                json.dump(history, f, indent=2)
            os.replace(path + ".tmp", path)
            if next_rates != rates:
                print("Next learning rates:", next_rates)
            if stop:
                print(f"Early stop at {epoch}, best epoch {best_epoch}")
                break

        if best_epoch is None or not os.path.isfile(best_checkpoint_path):
            raise RuntimeError(
                "No valid best checkpoint was produced. Check validation data "
                "and training loss values."
            )

        if args.val_only:
            print("Validation only. Best epoch:", best_epoch, "MAE:", best_val_mae,
                  "Student:", best_ratio, "checkpoint:", best_checkpoint_path)
            return

        # ---------------------------------------------------------------
    # Restore the best validation checkpoint and freeze its ratio.
    # ---------------------------------------------------------------
    checkpoint = torch_load_checkpoint(best_checkpoint_path, device)
    if is_hybrid:
        restore_model(engine.model_a, checkpoint["model_a"], device)
        restore_model(engine.model_b, checkpoint["model_b"], device)
        best_ratio = float(checkpoint["student_ratio"])
        engine.student_ratio = best_ratio
        engine.model_a.eval()
        engine.model_b.eval()
    else:
        restore_model(engine.model, checkpoint["model"], device)
        engine.model.eval()

    print(
        f"\nSelected epoch: {checkpoint['epoch']} | "
        f"Validation MAE: {checkpoint['val_mae']:.6f}"
    )
    if is_hybrid:
        print(
            f"Frozen validation-selected ratio: "
            f"Student={best_ratio:.1f}, Teacher={1.0-best_ratio:.1f}"
        )

    # ---------------------------------------------------------------
    # Final test evaluation. No hyperparameter/ratio search is performed.
    # ---------------------------------------------------------------
    print("\n=== Final Test Evaluation (fixed validation choices) ===")
    outputs_a = []
    outputs_b = []
    time_records = {"Student": [], "Teacher": [], "Ensemble": []}

    n_test_samples = len(dataloader["y_test"])
    real_test = target_to_numpy(dataloader["y_test"], device)

    for batch_index, (x, y, x_cluster, y_cluster) in enumerate(
        dataloader["test_loader_cluster"].get_iterator()
    ):
        testx = as_model_input(x, device)
        testx_cluster = as_model_input(x_cluster, device)

        with torch.no_grad():
            if is_hybrid:
                if batch_index == 0:
                    engine.model_a(testx, testx_cluster)
                    engine.model_b(testx, testx_cluster)
                    sync_device(device)

                sync_device(device)
                start_time = time.perf_counter()
                pred_a, _, _ = engine.model_a(testx, testx_cluster)
                sync_device(device)
                time_records["Student"].append(
                    (time.perf_counter() - start_time) * 1000.0
                )

                sync_device(device)
                start_time = time.perf_counter()
                pred_b, _, _ = engine.model_b(testx, testx_cluster)
                sync_device(device)
                time_records["Teacher"].append(
                    (time.perf_counter() - start_time) * 1000.0
                )

                time_records["Ensemble"].append(
                    time_records["Student"][-1]
                    + time_records["Teacher"][-1]
                )
                outputs_a.append(model_output_to_numpy(pred_a))
                outputs_b.append(model_output_to_numpy(pred_b))
            else:
                if batch_index == 0:
                    engine.model(testx, testx_cluster)
                    sync_device(device)

                sync_device(device)
                start_time = time.perf_counter()
                prediction, _, _ = engine.model(testx, testx_cluster)
                sync_device(device)
                time_records["Student"].append(
                    (time.perf_counter() - start_time) * 1000.0
                )
                outputs_a.append(model_output_to_numpy(prediction))

    if not outputs_a:
        raise RuntimeError("Test loader contains no batches.")

    prediction_a = np.concatenate(outputs_a, axis=0)[:n_test_samples]
    if is_hybrid:
        prediction_b = np.concatenate(outputs_b, axis=0)[:n_test_samples]
        final_prediction = (
            best_ratio * prediction_a
            + (1.0 - best_ratio) * prediction_b
        )
    else:
        prediction_b = None
        final_prediction = prediction_a

    if final_prediction.shape != real_test.shape:
        raise ValueError(
            f"Final test shape mismatch: prediction={final_prediction.shape}, "
            f"target={real_test.shape}"
        )

    def print_detailed_metrics(name, prediction, target):
        metrics_by_horizon = []
        print(f"\n--- {name} ---")
        for horizon in range(prediction.shape[2]):
            metrics = util.metric(
                prediction[:, :, horizon], target[:, :, horizon]
            )
            metrics_by_horizon.append(metrics)
            print(
                f"Horizon {horizon + 1:02d}: "
                f"MAE={metrics[0]:.6f}, "
                f"MAPE={metrics[1]:.6f}, "
                f"RMSE={metrics[2]:.6f}"
            )
        average = np.nanmean(
            np.asarray(metrics_by_horizon, dtype=np.float64), axis=0
        )
        print(
            f"Average: MAE={average[0]:.6f}, "
            f"MAPE={average[1]:.6f}, RMSE={average[2]:.6f}"
        )
        return average

    if is_hybrid:
        student_test_metrics = print_detailed_metrics(
            "Scenario B: Standalone Student", prediction_a, real_test
        )
        teacher_test_metrics = print_detailed_metrics(
            "Dense Teacher", prediction_b, real_test
        )
        cloud_test_metrics = print_detailed_metrics(
            f"Scenario A: Cloud Ensemble (Student ratio={best_ratio:.1f})",
            final_prediction,
            real_test,
        )
    else:
        student_test_metrics = print_detailed_metrics(
            f"{args.model} Test Result", final_prediction, real_test
        )
        teacher_test_metrics = None
        cloud_test_metrics = student_test_metrics

    # ---------------------------------------------------------------
    # Inference timing and honest efficiency reporting.
    # Unstructured zero weights do not automatically reduce dense-kernel FLOPs.
    # ---------------------------------------------------------------
    print("\n=== Inference Speed Report ===")
    for name, times in time_records.items():
        if times:
            avg_ms_batch = float(np.mean(times))
            throughput = (
                1000.0 * args.batch_size / avg_ms_batch
                if avg_ms_batch > 0 else float("inf")
            )
            print(
                f"{name}: {avg_ms_batch:.4f} ms/batch, "
                f"{throughput:.2f} samples/s"
            )

    baseline_model = engine.model_b if is_hybrid else engine.model
    student_model = engine.model_a if is_hybrid else engine.model

    dense_parameter_count = count_parameters(baseline_model)
    student_parameter_count = count_parameters(student_model)
    pruned_nonzero, pruned_total = count_pruned_parameters(student_model)
    actual_sparsity = (
        1.0 - pruned_nonzero / pruned_total
        if pruned_total > 0 else 0.0
    )

    unpruned_parameter_count = max(
        0, student_parameter_count - pruned_total
    )
    theoretical_nonzero_count = (
        unpruned_parameter_count + pruned_nonzero
    )
    raw_dense_payload_mb = (
        dense_parameter_count * 4.0 / (1024.0 * 1024.0)
    )
    raw_nonzero_payload_mb = (
        theoretical_nonzero_count * 4.0 / (1024.0 * 1024.0)
    )

    dense_size_mb = serialized_state_dict_size(
        baseline_model,
        os.path.join(params_path, "dense_size_tmp.pth"),
    )
    student_size_mb = serialized_state_dict_size(
        student_model,
        os.path.join(params_path, "student_size_tmp.pth"),
    )

    print("\n=== Model Size / Sparsity Report ===")
    print(f"Dense model parameters: {dense_parameter_count:,}")
    print(f"Student model parameters: {student_parameter_count:,}")
    print(f"Prunable weights: {pruned_total:,}")
    print(f"Non-zero prunable weights: {pruned_nonzero:,}")
    print(f"Measured mask sparsity: {actual_sparsity * 100:.2f}%")
    print(f"Dense state_dict size: {dense_size_mb:.4f} MB")
    print(f"Student state_dict size: {student_size_mb:.4f} MB")
    print(
        "Raw non-zero parameter payload lower bound "
        f"(excludes sparse indices/metadata): {raw_nonzero_payload_mb:.4f} MB"
    )
    print(
        "Note: state_dict files still store dense tensors. "
        "A real disk-size reduction requires sparse serialization."
    )

    dummy_x = torch.randn(
        1, args.in_dim, args.num_nodes, args.seq_length, device=device
    )
    dummy_x_cluster = torch.randn(
        1, args.in_dim_cluster, args.cluster_nodes, args.seq_length,
        device=device
    )
    dense_macs, _ = profile_model_macs(
        baseline_model, dummy_x, dummy_x_cluster
    )
    if dense_macs is not None:
        print(f"Dense-kernel MACs: {dense_macs / 1e9:.6f} G")
        print(f"Dense-kernel FLOPs (2 x MACs): {2*dense_macs / 1e9:.6f} G")
    print(
        "Sparse FLOPs speedup: not inferred from zero count; "
        "benchmark a sparse kernel/runtime to establish actual acceleration."
    )

    # Save reproducible predictions and the exact selected validation ratio.
    spatial_at = None
    parameter_adj = None
    with torch.no_grad():
        sample_x = as_model_input(dataloader["x_test"][:1], device)
        sample_x_cluster = as_model_input(
            dataloader["x_test_cluster"][:1], device
        )
        if is_hybrid:
            _, spatial_at, parameter_adj = engine.model_a(
                sample_x, sample_x_cluster
            )
        else:
            _, spatial_at, parameter_adj = engine.model(
                sample_x, sample_x_cluster
            )

    if isinstance(spatial_at, torch.Tensor):
        spatial_at = spatial_at.detach().cpu().numpy()
    if isinstance(parameter_adj, torch.Tensor):
        parameter_adj = parameter_adj.detach().cpu().numpy()

    prediction_path = os.path.join(
        params_path, f"{args.model}_prediction_results.npz"
    )
    np.savez_compressed(
        prediction_path,
        prediction=final_prediction,
        student_prediction=prediction_a,
        teacher_prediction=(
            prediction_b if prediction_b is not None else np.array([])
        ),
        ground_truth=real_test,
        student_ratio=(
            np.asarray(best_ratio, dtype=np.float32)
            if best_ratio is not None else np.asarray(np.nan)
        ),
        spatial_at=(
            spatial_at if spatial_at is not None else np.array([0])
        ),
        parameter_adj=(
            parameter_adj if parameter_adj is not None else np.array([0])
        ),
    )

    print(f"\nBest checkpoint: {best_checkpoint_path}")
    print(f"Prediction archive: {prediction_path}")
    print("Test set was used only for final evaluation, not ratio selection.")


if __name__ == "__main__":
    main()
