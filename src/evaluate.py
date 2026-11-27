"""Model evaluation, metrics computation, and comparison plotting."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.backend_compat import load_model_compat, predict_proba_compat
from src.data_preprocessing import load_or_build_manifest, load_split_arrays


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute (num_classes x num_classes) confusion matrix without external sklearn dependency."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_binary_roc_auc(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact ROC-AUC via rank-sum / Mann-Whitney U statistic."""
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = np.sum(y_true_bin == 1)
    neg = np.sum(y_true_bin == 0)
    if pos == 0 or neg == 0:
        return 0.0

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y_true_bin[order]

    # Average ranks for ties
    n = len(scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1

    pos_rank_sum = np.sum(ranks[sorted_labels == 1])
    auc = (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def compute_classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str] = config.CLASS_NAMES,
) -> Dict:
    """Compute 4-class and binary drowsy/alert classification metrics."""
    num_classes = len(class_names)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.argmax(probs, axis=1)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes)

    per_class = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for idx, cls_name in enumerate(class_names):
        tp = float(cm[idx, idx])
        fp = float(np.sum(cm[:, idx]) - tp)
        fn = float(np.sum(cm[idx, :]) - tp)
        support = int(np.sum(cm[idx, :]))

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
            "correct": int(tp),
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    total = max(int(np.sum(supports)), 1)
    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(np.mean(f1s))
    weighted_f1 = float(np.sum(np.array(f1s) * np.array(supports)) / total)

    # Binary drowsiness mapping: Drowsy = {Closed_Eyes(0), Yawn(3)}, Alert = {No_yawn(1), Open_Eyes(2)}
    drowsy_indices = [i for i, c in enumerate(class_names) if c in config.DROWSY_CLASS_NAMES]
    y_true_bin = np.isin(y_true, drowsy_indices).astype(np.int64)
    y_pred_bin = np.isin(y_pred, drowsy_indices).astype(np.int64)
    drowsy_scores = np.sum(probs[:, drowsy_indices], axis=1)

    tp_b = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp_b = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn_b = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    tn_b = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    bin_acc = float(np.mean(y_true_bin == y_pred_bin))
    bin_prec = tp_b / (tp_b + fp_b) if (tp_b + fp_b) > 0 else 0.0
    bin_rec = tp_b / (tp_b + fn_b) if (tp_b + fn_b) > 0 else 0.0
    bin_spec = tn_b / (tn_b + fp_b) if (tn_b + fp_b) > 0 else 0.0
    bin_f1 = (2 * bin_prec * bin_rec / (bin_prec + bin_rec)) if (bin_prec + bin_rec) > 0 else 0.0
    bin_auc = compute_binary_roc_auc(y_true_bin, drowsy_scores)

    return {
        "samples": int(len(y_true)),
        "accuracy": round(accuracy, 6),
        "accuracy_pct": round(accuracy * 100.0, 2),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "binary_drowsiness": {
            "accuracy": round(bin_acc, 6),
            "accuracy_pct": round(bin_acc * 100.0, 2),
            "precision": round(bin_prec, 4),
            "recall_sensitivity": round(bin_rec, 4),
            "specificity": round(bin_spec, 4),
            "f1": round(bin_f1, 4),
            "roc_auc": round(bin_auc, 4),
            "tp": tp_b,
            "fp": fp_b,
            "fn": fn_b,
            "tn": tn_b,
        },
    }


def evaluate_model_on_records(
    model_path: Path,
    test_records: Sequence[Dict],
    img_size: Tuple[int, int],
    apply_clahe: bool,
    normalize_mode: str,
    unique_indices: Optional[Sequence[int]] = None,
) -> Tuple[Dict, np.ndarray]:
    """Load a model, run batched evaluation on test records, and measure latency."""
    X_test, y_test = load_split_arrays(
        test_records,
        target_size=img_size,
        apply_clahe=apply_clahe,
        normalize_mode=normalize_mode,
    )
    model = load_model_compat(model_path, compile_model=False)

    # Warmup call before timing
    _ = predict_proba_compat(model, X_test[:1])
    t0 = time.perf_counter()
    probs = predict_proba_compat(model, X_test, batch_size=64)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics = compute_classification_metrics(y_test, probs)
    metrics["model_path"] = str(model_path)
    metrics["model_size_mb"] = round(model_path.stat().st_size / (1024 * 1024), 2)
    metrics["latency_ms_per_image"] = round(elapsed_ms / max(len(X_test), 1), 3)

    if unique_indices:
        idx = np.asarray(unique_indices, dtype=np.int64)
        uniq_metrics = compute_classification_metrics(y_test[idx], probs[idx])
        metrics["deduplicated_test_accuracy_pct"] = uniq_metrics["accuracy_pct"]
        metrics["deduplicated_test_macro_f1"] = uniq_metrics["macro_f1"]
        metrics["deduplicated_test_samples"] = uniq_metrics["samples"]

    return metrics, probs


def plot_confusion_matrices(
    trained_cm: np.ndarray,
    baseline_cm: Optional[np.ndarray],
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    """Plot confusion matrix comparison (Baseline vs Trained)."""
    cols = 2 if baseline_cm is not None else 1
    fig, axes = plt.subplots(1, cols, figsize=(6.2 * cols, 5.2))
    if cols == 1:
        axes = [axes]

    panels = []
    if baseline_cm is not None:
        panels.append(("Baseline CNN (Test)", baseline_cm, axes[0]))
        panels.append(("Trained MobileNetV2 (Test)", trained_cm, axes[1]))
    else:
        panels.append(("Trained MobileNetV2 (Test)", trained_cm, axes[0]))

    for title, cm, ax in panels:
        row_sums = cm.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm, np.maximum(row_sums, 1), dtype=np.float64)
        im = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title)
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=25, ha="right")
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                pct = norm_cm[i, j] * 100.0
                color = "white" if norm_cm[i, j] > 0.55 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=8.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_baseline_vs_trained(
    trained_metrics: Dict,
    baseline_metrics: Optional[Dict],
    class_names: Sequence[str],
    output_path: Path,
) -> None:
    """Plot bar chart comparing Baseline vs Trained accuracy, binary accuracy, and per-class recall."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: summary metrics
    labels = ["4-Class Acc (%)", "Binary Drowsy Acc (%)", "Macro F1 (%)"]
    trained_vals = [
        trained_metrics["accuracy_pct"],
        trained_metrics["binary_drowsiness"]["accuracy_pct"],
        trained_metrics["macro_f1"] * 100.0,
    ]
    x = np.arange(len(labels))
    width = 0.35

    if baseline_metrics is not None:
        base_vals = [
            baseline_metrics["accuracy_pct"],
            baseline_metrics["binary_drowsiness"]["accuracy_pct"],
            baseline_metrics["macro_f1"] * 100.0,
        ]
        b1 = axes[0].bar(x - width / 2, base_vals, width, label="Baseline CNN", color="#94a3b8")
        b2 = axes[0].bar(x + width / 2, trained_vals, width, label="Trained MobileNetV2", color="#10b981")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5)
    else:
        b2 = axes[0].bar(x, trained_vals, width * 1.3, label="Trained MobileNetV2", color="#10b981")
        for bar in b2:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5)

    axes[0].axhline(95.0, color="#ef4444", linestyle="--", linewidth=1.2, label="95% Target")
    axes[0].set_ylim(0, 108)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_title("Overall Performance Comparison")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")

    # Right panel: per-class recall
    cx = np.arange(len(class_names))
    t_rec = [trained_metrics["per_class"][c]["recall"] * 100.0 for c in class_names]
    if baseline_metrics is not None:
        b_rec = [baseline_metrics["per_class"][c]["recall"] * 100.0 for c in class_names]
        rb1 = axes[1].bar(cx - width / 2, b_rec, width, label="Baseline CNN", color="#f59e0b")
        rb2 = axes[1].bar(cx + width / 2, t_rec, width, label="Trained MobileNetV2", color="#3b82f6")
        for bar in list(rb1) + list(rb2):
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5)
    else:
        rb2 = axes[1].bar(cx, t_rec, width * 1.3, label="Trained MobileNetV2", color="#3b82f6")
        for bar in rb2:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8.5)

    axes[1].axhline(95.0, color="#ef4444", linestyle="--", linewidth=1.2, label="95% Target")
    axes[1].set_ylim(0, 108)
    axes[1].set_xticks(cx)
    axes[1].set_xticklabels(class_names, rotation=15)
    axes[1].set_title("Per-Class Recall (%)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_all() -> Dict:
    """Evaluate trained model and baseline model on Test split, save report & plots."""
    config.ensure_directories()
    manifest = load_or_build_manifest()
    test_records = manifest["splits"]["Test"]
    unique_indices = manifest.get("test_unique_indices")

    trained_path = (
        config.TRAINED_MODEL_KERAS_PATH
        if config.TRAINED_MODEL_KERAS_PATH.exists() and config.TRAINED_MODEL_KERAS_PATH.stat().st_size > 0
        else config.TRAINED_MODEL_H5_PATH
    )
    print(f"[EVAL] Evaluating trained model: {trained_path}")
    trained_metrics, trained_probs = evaluate_model_on_records(
        trained_path,
        test_records,
        img_size=config.IMG_SIZE,
        apply_clahe=config.APPLY_CLAHE,
        normalize_mode=config.NORMALIZE_MODE,
        unique_indices=unique_indices,
    )

    # Verify .h5 parity if both exist
    h5_parity_max_diff = None
    if config.TRAINED_MODEL_H5_PATH.exists() and config.TRAINED_MODEL_H5_PATH.stat().st_size > 0:
        X_sample, _ = load_split_arrays(
            test_records[:32],
            target_size=config.IMG_SIZE,
            apply_clahe=config.APPLY_CLAHE,
            normalize_mode=config.NORMALIZE_MODE,
        )
        m_h5 = load_model_compat(config.TRAINED_MODEL_H5_PATH, compile_model=False)
        p_h5 = predict_proba_compat(m_h5, X_sample)
        h5_parity_max_diff = float(np.max(np.abs(trained_probs[:32] - p_h5)))

    baseline_metrics = None
    if config.BASELINE_MODEL_PATH.exists() and config.BASELINE_MODEL_PATH.stat().st_size > 0:
        print(f"[EVAL] Evaluating baseline model: {config.BASELINE_MODEL_PATH}")
        baseline_metrics, _ = evaluate_model_on_records(
            config.BASELINE_MODEL_PATH,
            test_records,
            img_size=config.BASELINE_IMG_SIZE,
            apply_clahe=False,
            normalize_mode="zero_one",
            unique_indices=unique_indices,
        )

    plot_confusion_matrices(
        np.asarray(trained_metrics["confusion_matrix"]),
        np.asarray(baseline_metrics["confusion_matrix"]) if baseline_metrics else None,
        config.CLASS_NAMES,
        config.PLOTS_DIR / "confusion_matrix.png",
    )
    plot_baseline_vs_trained(
        trained_metrics,
        baseline_metrics,
        config.CLASS_NAMES,
        config.PLOTS_DIR / "baseline_vs_trained.png",
    )
    if config.TRAINING_METADATA_PATH.exists() and config.TRAINING_METADATA_PATH.stat().st_size > 0:
        from src.train import plot_training_curves

        with open(config.TRAINING_METADATA_PATH, "r", encoding="utf-8") as handle:
            meta = json.load(handle)
        plot_training_curves(
            meta.get("history_stage1", {}),
            meta.get("history_stage2", {}),
            config.PLOTS_DIR / "accuracy_loss_curve.png",
        )

    report = {
        "trained_model": trained_metrics,
        "baseline_model": baseline_metrics,
        "accuracy_gain_pct": (
            round(trained_metrics["accuracy_pct"] - baseline_metrics["accuracy_pct"], 2)
            if baseline_metrics
            else None
        ),
        "h5_keras_max_prob_diff": h5_parity_max_diff,
    }
    with open(config.EVALUATION_REPORT_PATH, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(
        f"[EVAL] Trained Test Accuracy: {trained_metrics['accuracy_pct']:.2f}% | "
        f"Binary Drowsy Acc: {trained_metrics['binary_drowsiness']['accuracy_pct']:.2f}% | "
        f"Macro F1: {trained_metrics['macro_f1']*100:.2f}%"
    )
    if baseline_metrics:
        print(
            f"[EVAL] Baseline Test Accuracy: {baseline_metrics['accuracy_pct']:.2f}% "
            f"(Gain: +{report['accuracy_gain_pct']:.2f}%)"
        )
    return report


if __name__ == "__main__":
    evaluate_all()
