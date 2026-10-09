import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
import torch


def calibrate_decision_threshold(model, X_val, y_val, num_candidates=50):
    """
    Calibrates the optimal operational AML decision threshold tau* on a dedicated validation set.
    Prevents test-set snooping / leakage.
    """
    model.eval()
    with torch.no_grad():
        if hasattr(model, "_module"):
            logits, _ = model._module(torch.tensor(X_val, dtype=torch.float32))
        else:
            logits, _ = model(torch.tensor(X_val, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    p_min, p_max = float(probs.min()), float(probs.max())
    if p_max <= p_min:
        return 0.5

    candidate_thresholds = np.linspace(p_min, p_max, num_candidates)[1:-1]
    best_f1, best_th = -1.0, 0.5
    for th in candidate_thresholds:
        preds = (probs >= th).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)

    return best_th


def evaluate_model_performance(model, X_test, y_test, threshold=None, X_val=None, y_val=None):
    """
    Evaluates AML classification performance on a held-out test dataset.
    
    If X_val and y_val are provided, threshold is calibrated strictly on validation data
    before being applied out-of-sample to test data.
    
    Returns:
        dict containing: pr_auc, roc_auc, f1, precision, recall, fnr, brier_score, threshold
    """
    model.eval()
    with torch.no_grad():
        if hasattr(model, "_module"):
            logits, _ = model._module(torch.tensor(X_test, dtype=torch.float32))
        else:
            logits, _ = model(torch.tensor(X_test, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    # Threshold determination (validation calibration or explicit threshold)
    if threshold is not None:
        eval_threshold = float(threshold)
    elif X_val is not None and y_val is not None:
        eval_threshold = calibrate_decision_threshold(model, X_val, y_val)
    else:
        # Fallback: search on empirical range if no validation set is supplied
        p_min, p_max = float(probs.min()), float(probs.max())
        eval_threshold = (p_min + p_max) / 2.0 if p_max > p_min else 0.5

    preds = (probs >= eval_threshold).astype(int)

    f1 = f1_score(y_test, preds, zero_division=0)
    precision = precision_score(y_test, preds, zero_division=0)
    recall = recall_score(y_test, preds, zero_division=0)

    try:
        pr_auc = average_precision_score(y_test, probs)
    except Exception:
        pr_auc = 0.0

    try:
        roc_auc = roc_auc_score(y_test, probs)
    except Exception:
        roc_auc = 0.5

    try:
        brier = brier_score_loss(y_test, probs)
    except Exception:
        brier = 0.0

    tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fnr": float(fnr),
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "brier_score": float(brier),
        "threshold": float(eval_threshold),
    }


def plot_publication_results(
    history,
    bank_summaries,
    save_path="experiment_results.png",
    title_suffix=""
):
    """
    Generates a 4-panel publication-quality figure (300 DPI) for SOV-FEDAML.
    Supports both single-seed and multi-seed aggregated data (with shaded std error bands).
    """
    plt.style.use("default")
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), dpi=300)

    is_multiseed = "f1_mean" in history
    num_rounds = len(history["f1_mean"] if is_multiseed else history["f1"])
    rounds = range(1, num_rounds + 1)

    # ------------------ PANEL A: F1-Score & PR-AUC Convergence ------------------
    if is_multiseed:
        f1_m, f1_s = np.array(history["f1_mean"]), np.array(history["f1_std"])
        pr_m, pr_s = np.array(history["pr_auc_mean"]), np.array(history["pr_auc_std"])
        axs[0, 0].plot(rounds, f1_m, marker="o", color="#1f77b4", linewidth=2.5, label="SOV-FEDAML F1 (Mean)")
        axs[0, 0].fill_between(rounds, f1_m - f1_s, f1_m + f1_s, color="#1f77b4", alpha=0.2)
        axs[0, 0].plot(rounds, pr_m, marker="^", color="#2ca02c", linewidth=2.0, linestyle=":", label="SOV-FEDAML PR-AUC (Mean)")
        axs[0, 0].fill_between(rounds, pr_m - pr_s, pr_m + pr_s, color="#2ca02c", alpha=0.15)
        base_f1 = history.get("baseline_f1_mean", history.get("baseline_f1", 0.0))
        axs[0, 0].axhline(y=base_f1, color="red", linestyle="--", linewidth=1.8, label=f"Isolated Silos Avg F1 ({base_f1:.3f})")
    else:
        axs[0, 0].plot(rounds, history["f1"], marker="o", color="#1f77b4", linewidth=2.5, label="SOV-FEDAML F1")
        if "pr_auc" in history:
            axs[0, 0].plot(rounds, history["pr_auc"], marker="^", color="#2ca02c", linewidth=2.0, linestyle=":", label="PR-AUC")
        base_f1 = history.get("baseline_f1", 0.0)
        axs[0, 0].axhline(y=base_f1, color="red", linestyle="--", linewidth=1.8, label=f"Isolated Silos Avg F1 ({base_f1:.3f})")

    axs[0, 0].set_title("A: Cross-Bank Detection Convergence", fontsize=12, fontweight="bold")
    axs[0, 0].set_xlabel("Federated Training Rounds", fontsize=10)
    axs[0, 0].set_ylabel("Metric Score", fontsize=10)
    axs[0, 0].set_ylim(-0.02, 1.02)
    axs[0, 0].legend(loc="lower right", framealpha=0.9)
    axs[0, 0].grid(True, alpha=0.3)

    # ------------------ PANEL B: False Negative Rate (FNR) ------------------
    if is_multiseed:
        fnr_m, fnr_s = np.array(history["fnr_mean"]), np.array(history["fnr_std"])
        axs[0, 1].plot(rounds, fnr_m, marker="s", color="#d62728", linewidth=2.5, label="SOV-FEDAML FNR (Miss Rate)")
        axs[0, 1].fill_between(rounds, fnr_m - fnr_s, fnr_m + fnr_s, color="#d62728", alpha=0.2)
        base_fnr = history.get("baseline_fnr_mean", history.get("baseline_fnr", 0.0))
        axs[0, 1].axhline(y=base_fnr, color="gray", linestyle="--", linewidth=1.8, label=f"Isolated Baseline FNR ({base_fnr:.3f})")
    else:
        axs[0, 1].plot(rounds, history["fnr"], marker="s", color="#d62728", linewidth=2.5, label="SOV-FEDAML FNR")
        base_fnr = history.get("baseline_fnr", 0.0)
        axs[0, 1].axhline(y=base_fnr, color="gray", linestyle="--", linewidth=1.8, label=f"Isolated Baseline FNR ({base_fnr:.3f})")

    axs[0, 1].set_title("B: False Negative Rate (FNR) Reduction", fontsize=12, fontweight="bold")
    axs[0, 1].set_xlabel("Federated Training Rounds", fontsize=10)
    axs[0, 1].set_ylabel("FNR (Missed Laundering Proportion)", fontsize=10)
    axs[0, 1].set_ylim(-0.02, 1.02)
    axs[0, 1].legend(loc="upper right", framealpha=0.9)
    axs[0, 1].grid(True, alpha=0.3)

    # ------------------ PANEL C: Precision vs Recall Trajectory ------------------
    if is_multiseed:
        p_m, p_s = np.array(history["precision_mean"]), np.array(history["precision_std"])
        r_m, r_s = np.array(history["recall_mean"]), np.array(history["recall_std"])
        axs[1, 0].plot(rounds, p_m, marker="^", color="#2ca02c", linewidth=2, label="Precision (Mean)")
        axs[1, 0].fill_between(rounds, p_m - p_s, p_m + p_s, color="#2ca02c", alpha=0.15)
        axs[1, 0].plot(rounds, r_m, marker="v", color="#ff7f0e", linewidth=2, label="Recall (Mean)")
        axs[1, 0].fill_between(rounds, r_m - r_s, r_m + r_s, color="#ff7f0e", alpha=0.15)
    else:
        axs[1, 0].plot(rounds, history["precision"], marker="^", color="#2ca02c", linewidth=2, label="Precision")
        axs[1, 0].plot(rounds, history["recall"], marker="v", color="#ff7f0e", linewidth=2, label="Recall (Detection Rate)")

    axs[1, 0].set_title("C: Precision & Recall Operational Trajectory", fontsize=12, fontweight="bold")
    axs[1, 0].set_xlabel("Federated Training Rounds", fontsize=10)
    axs[1, 0].set_ylabel("Score", fontsize=10)
    axs[1, 0].set_ylim(-0.02, 1.02)
    axs[1, 0].legend(loc="center right", framealpha=0.9)
    axs[1, 0].grid(True, alpha=0.3)

    # ------------------ PANEL D: Dirichlet Silo Heterogeneity ------------------
    names = [b["short_name"] for b in bank_summaries]
    nodes = [b["num_nodes"] for b in bank_summaries]
    frauds = [b["num_illicit"] for b in bank_summaries]
    rates = [b["fraud_rate"] * 100 for b in bank_summaries]

    x = np.arange(len(names))
    w = 0.35
    ax_d = axs[1, 1]
    b1 = ax_d.bar(x - w / 2, nodes, w, label="Total Silo Volume", color="#4c72b0", alpha=0.85)
    b2 = ax_d.bar(x + w / 2, [f * 10 for f in frauds], w, label="Illicit Volume (x10)", color="#c44e52", alpha=0.85)

    ax_d.set_title("D: Non-IID Dirichlet Data Heterogeneity (Dir(alpha))", fontsize=12, fontweight="bold")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([f"{n}\n({r:.1f}% illicit)" for n, r in zip(names, rates)], rotation=15, ha="right", fontsize=8)
    ax_d.set_ylabel("Transaction Node Count", fontsize=10)
    ax_d.legend(loc="upper right", framealpha=0.9)
    ax_d.grid(True, alpha=0.3)

    if title_suffix:
        fig.suptitle(f"SOV-FEDAML Benchmark: {title_suffix}", fontsize=14, fontweight="bold", y=1.00)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
