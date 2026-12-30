# -*- coding: utf-8 -*-
"""
Plot actual Teacher and pruned Student weights from a format_version=2
checkpoint produced by train_CoEvo_MCGCN.py.

This replaces the former synthetic random 64x64 matrix illustration.
"""

import argparse
import os

import numpy as np
import torch
import matplotlib.pyplot as plt


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def tensor_to_matrix(tensor):
    array = tensor.detach().cpu().numpy()
    if array.ndim == 1:
        array = array.reshape(1, -1)
    elif array.ndim > 2:
        array = array.reshape(array.shape[0], -1)
    return array


def main():
    parser = argparse.ArgumentParser(
        description="Plot actual Student/Teacher pruning weights."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./garage/JiNan_City/Distill_ESHGCN/best_checkpoint.pt",
    )
    parser.add_argument(
        "--parameter",
        type=str,
        default=None,
        help="Exact state_dict parameter name. Default: largest common weight tensor.",
    )
    parser.add_argument("--max_rows", type=int, default=64)
    parser.add_argument("--max_cols", type=int, default=64)
    parser.add_argument(
        "--output",
        type=str,
        default="pruning_weight_comparison.pdf",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint.get("format_version") != 2:
        raise RuntimeError(
            "Expected a format_version=2 checkpoint from the revised "
            "training script. Synthetic weights are not used as a fallback."
        )
    if "model_a" not in checkpoint or "model_b" not in checkpoint:
        raise RuntimeError(
            "This plot requires a Distill_ESHGCN checkpoint containing "
            "both Student and Teacher models."
        )

    student_state = checkpoint["model_a"]["state_dict"]
    teacher_state = checkpoint["model_b"]["state_dict"]

    if args.parameter:
        parameter_name = args.parameter
        if parameter_name not in student_state or parameter_name not in teacher_state:
            raise KeyError(
                f"Parameter '{parameter_name}' was not found in both models."
            )
    else:
        candidates = []
        for name, student_tensor in student_state.items():
            if (
                name.endswith("weight")
                and name in teacher_state
                and student_tensor.ndim >= 2
                and tuple(student_tensor.shape)
                == tuple(teacher_state[name].shape)
            ):
                candidates.append((student_tensor.numel(), name))

        if not candidates:
            raise RuntimeError(
                "No matching multi-dimensional weight tensors were found."
            )

        candidates.sort(reverse=True)
        parameter_name = candidates[0][1]

    student_matrix = tensor_to_matrix(student_state[parameter_name])
    teacher_matrix = tensor_to_matrix(teacher_state[parameter_name])

    # Crop only for visualization; no weights are modified in the checkpoint.
    rows = min(args.max_rows, student_matrix.shape[0])
    cols = min(args.max_cols, student_matrix.shape[1])
    student_matrix = student_matrix[:rows, :cols]
    teacher_matrix = teacher_matrix[:rows, :cols]

    shared_limit = max(
        float(np.max(np.abs(student_matrix))),
        float(np.max(np.abs(teacher_matrix))),
        1e-12,
    )

    student_sparsity = float(np.mean(student_matrix == 0.0))
    teacher_sparsity = float(np.mean(teacher_matrix == 0.0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    image_teacher = axes[0].imshow(
        teacher_matrix,
        cmap="coolwarm",
        vmin=-shared_limit,
        vmax=shared_limit,
        aspect="auto",
        interpolation="nearest",
    )
    axes[0].set_title(
        f"Dense Teacher\nzero ratio={teacher_sparsity:.2%}"
    )
    axes[0].set_xlabel("Flattened input dimension")
    axes[0].set_ylabel("Output channel")

    axes[1].imshow(
        student_matrix,
        cmap="coolwarm",
        vmin=-shared_limit,
        vmax=shared_limit,
        aspect="auto",
        interpolation="nearest",
    )
    axes[1].set_title(
        f"Pruned Student\nzero ratio={student_sparsity:.2%}"
    )
    axes[1].set_xlabel("Flattened input dimension")
    axes[1].set_ylabel("Output channel")

    fig.colorbar(
        image_teacher,
        ax=axes,
        shrink=0.85,
        label="Weight value",
    )
    fig.suptitle(
        f"Actual checkpoint weights: {parameter_name}\n"
        f"Epoch {checkpoint.get('epoch', 'unknown')}",
        fontsize=11,
    )

    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Parameter visualized: {parameter_name}")
    print(f"Student zero ratio in displayed crop: {student_sparsity:.4%}")
    print(f"Teacher zero ratio in displayed crop: {teacher_sparsity:.4%}")
    print(f"Figure saved to: {args.output}")


if __name__ == "__main__":
    main()
