"""Student 3: Failure Prediction Calibration and Evaluation.

Evaluates the handoff predictions from Student 1 (controlled sensor drift) and
Student 2 (predictive entropy and ensemble-based uncertainty) in
``student_handoff_inputs.csv``:
  1. Relationship between uncertainty and prediction errors (statistical tests,
     correlations, error-detection AUROC/AUPRC, and risk-coverage capture).
  2. Reliability diagrams across normal and drifted operating regimes.
  3. Expected Calibration Error (ECE), Maximum Calibration Error (MCE), Adaptive
     Calibration Error (ACE), Brier score (+ Murphy decomposition), and NLL.
  4. Before- vs. after-drift calibration comparison + out-of-sample post-hoc
     calibration (Temperature Scaling & Platt Scaling) evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize


DRIFT_ORDER = ["normal", "mean_shift", "variance_shift", "combined_shift"]
DRIFT_LABELS = {
    "normal": "Normal (Baseline)",
    "mean_shift": "Mean Shift",
    "variance_shift": "Variance Shift",
    "combined_shift": "Combined Shift",
    "all_drifted": "All Drifted (Pooled)",
    "overall": "Overall (All Regimes)",
}
DRIFT_COLORS = {
    "normal": "#1f77b4",
    "mean_shift": "#ff7f0e",
    "variance_shift": "#2ca02c",
    "combined_shift": "#d62728",
}


def safe_logit(p: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))


def nll_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-12) -> float:
    p_clip = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p_clip) + (1.0 - y_true) * np.log(1.0 - p_clip)))


def brier_decomposition(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Compute Brier score and Murphy's 3-term decomposition (Reliability - Resolution + Uncertainty)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    base_rate = float(np.mean(y_true))
    brier = float(np.mean((y_prob - y_true) ** 2))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = 0.0
    resolution = 0.0
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            mask = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            p_bar = float(np.mean(y_prob[mask]))
            o_bar = float(np.mean(y_true[mask]))
            reliability += (cnt / n) * ((p_bar - o_bar) ** 2)
            resolution += (cnt / n) * ((o_bar - base_rate) ** 2)

    uncertainty = base_rate * (1.0 - base_rate)
    return {
        "brier_score": brier,
        "brier_reliability": float(reliability),
        "brier_resolution": float(resolution),
        "brier_uncertainty": float(uncertainty),
    }


def compute_reliability_bins(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, float, pd.DataFrame]:
    """Compute equal-width probability calibration bins, ECE, and MCE."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    bins = np.linspace(0.0, 1.0, n_bins + 1)

    rows = []
    ece = 0.0
    mce = 0.0
    for i in range(n_bins):
        lo, hi = float(bins[i]), float(bins[i + 1])
        if i < n_bins - 1:
            mask = (y_prob >= lo) & (y_prob < hi)
        else:
            mask = (y_prob >= lo) & (y_prob <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mean_prob = float(np.mean(y_prob[mask]))
            emp_freq = float(np.mean(y_true[mask]))
            gap = abs(emp_freq - mean_prob)
            signed_bias = mean_prob - emp_freq  # >0 => overconfident for positive class
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            mean_prob = np.nan
            emp_freq = np.nan
            gap = np.nan
            signed_bias = np.nan
        rows.append(
            {
                "bin_idx": i,
                "bin_lower": lo,
                "bin_upper": hi,
                "bin_center": 0.5 * (lo + hi),
                "count": cnt,
                "fraction_of_samples": cnt / n if n > 0 else 0.0,
                "mean_predicted_prob": mean_prob,
                "empirical_failure_rate": emp_freq,
                "abs_calibration_gap": gap,
                "signed_overconfidence": signed_bias,
            }
        )
    return float(ece), float(mce), pd.DataFrame(rows)


def compute_confidence_ece(
    y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray | None = None, n_bins: int = 10
) -> tuple[float, float]:
    """Compute confidence-based ECE using max(p, 1-p) against prediction correctness."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    conf = np.maximum(y_prob, 1.0 - y_prob)
    if y_pred is None:
        acc = (y_true == (y_prob >= 0.5).astype(int)).astype(float)
    else:
        acc = (y_true == np.asarray(y_pred, dtype=int)).astype(float)

    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (conf >= bins[i]) & (conf < bins[i + 1])
        else:
            mask = (conf >= bins[i]) & (conf <= bins[i + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            gap = abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
            ece += (cnt / n) * gap
            mce = max(mce, gap)
    return float(ece), float(mce)


def compute_adaptive_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 20) -> float:
    """Compute Adaptive Calibration Error (ACE) via equal-mass quantile bins."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    order = np.argsort(y_prob)
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    splits_y = np.array_split(y_sorted, n_bins)
    splits_p = np.array_split(p_sorted, n_bins)
    n = len(y_true)
    ace = 0.0
    for ys, ps in zip(splits_y, splits_p):
        if len(ys) > 0:
            ace += (len(ys) / n) * abs(float(np.mean(ys)) - float(np.mean(ps)))
    return float(ace)


def compute_auroc_and_auprc(y_binary: np.ndarray, scores: np.ndarray) -> tuple[float, float, float]:
    """Compute exact AUROC (Mann-Whitney U), p-value, and AUPRC without sklearn."""
    y_binary = np.asarray(y_binary, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_binary == 1]
    neg = scores[y_binary == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan, np.nan, np.nan

    u_stat, p_val = stats.mannwhitneyu(pos, neg, alternative="greater")
    auroc = float(u_stat / (len(pos) * len(neg)))

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_binary[order]
    tp_cum = np.cumsum(y_sorted)
    precision = tp_cum / (np.arange(len(y_sorted)) + 1.0)
    auprc = float(np.sum(precision[y_sorted == 1]) / np.sum(y_binary == 1))
    return auroc, float(p_val), auprc


def evaluate_uncertainty_vs_errors(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate predictive_entropy and ensemble_uncertainty against prediction errors."""
    df = df.copy()
    df["is_error"] = (~df["is_correct"]).astype(int)

    subsets: list[tuple[str, pd.DataFrame]] = [("overall", df)]
    for dt in DRIFT_ORDER:
        subsets.append((dt, df[df["drift_type"] == dt]))
    subsets.append(("all_drifted", df[df["drift_type"] != "normal"]))

    metric_rows = []
    for regime, sub in subsets:
        err = sub["is_error"].to_numpy()
        n_total = len(sub)
        n_err = int(np.sum(err))
        n_fp = int(np.sum((sub["y_true"] == 0) & (sub["y_pred"] == 1)))
        n_fn = int(np.sum((sub["y_true"] == 1) & (sub["y_pred"] == 0)))
        for ucol in ["predictive_entropy", "ensemble_uncertainty"]:
            u = sub[ucol].to_numpy()
            u_err = u[err == 1]
            u_ok = u[err == 0]
            r_pb, p_pb = stats.pointbiserialr(err, u)
            rho_sp, p_sp = stats.spearmanr(err, u)
            auroc, p_mw, auprc = compute_auroc_and_auprc(err, u)
            mean_ok = float(np.mean(u_ok))
            mean_err = float(np.mean(u_err))
            metric_rows.append(
                {
                    "regime": regime,
                    "uncertainty_metric": ucol,
                    "n_samples": n_total,
                    "n_errors": n_err,
                    "error_rate": n_err / n_total,
                    "n_fp": n_fp,
                    "n_fn": n_fn,
                    "mean_correct": mean_ok,
                    "std_correct": float(np.std(u_ok, ddof=1)),
                    "median_correct": float(np.median(u_ok)),
                    "iqr_correct": float(np.percentile(u_ok, 75) - np.percentile(u_ok, 25)),
                    "mean_error": mean_err,
                    "std_error": float(np.std(u_err, ddof=1)),
                    "median_error": float(np.median(u_err)),
                    "iqr_error": float(np.percentile(u_err, 75) - np.percentile(u_err, 25)),
                    "mean_ratio_error_to_correct": mean_err / mean_ok if mean_ok > 0 else np.nan,
                    "point_biserial_r": float(r_pb),
                    "point_biserial_p": float(p_pb),
                    "spearman_rho": float(rho_sp),
                    "spearman_p": float(p_sp),
                    "error_auroc": auroc,
                    "mann_whitney_p": p_mw,
                    "error_auprc": auprc,
                    "auprc_lift_over_baseline": auprc / (n_err / n_total) if n_err > 0 else np.nan,
                }
            )

    # Selective prediction / uncertainty threshold capture across the full dataset
    thresh_rows = []
    thresholds = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4]
    total_err = int(df["is_error"].sum())
    n_all = len(df)
    for ucol in ["predictive_entropy", "ensemble_uncertainty"]:
        u = df[ucol].to_numpy()
        err = df["is_error"].to_numpy()
        for th in thresholds:
            flagged = u >= th
            n_flag = int(np.sum(flagged))
            err_caught = int(np.sum(err[flagged]))
            err_remaining = total_err - err_caught
            n_kept = n_all - n_flag
            thresh_rows.append(
                {
                    "uncertainty_metric": ucol,
                    "threshold": th,
                    "flagged_count": n_flag,
                    "flagged_pct": 100.0 * n_flag / n_all,
                    "coverage_pct": 100.0 * n_kept / n_all,
                    "errors_captured": err_caught,
                    "total_errors": total_err,
                    "error_recall_pct": 100.0 * err_caught / total_err,
                    "error_rate_flagged_pct": 100.0 * err_caught / n_flag if n_flag > 0 else 0.0,
                    "selective_risk_kept_pct": 100.0 * err_remaining / n_kept if n_kept > 0 else 0.0,
                }
            )

    return pd.DataFrame(metric_rows), pd.DataFrame(thresh_rows)


def evaluate_calibration_by_drift(
    df: pd.DataFrame, bootstrap_iters: int = 400, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ECE, MCE, ACE, Brier score, NLL, and bootstrap CIs before and after drift."""
    rng = np.random.default_rng(seed)
    subsets: list[tuple[str, pd.DataFrame]] = []
    for dt in DRIFT_ORDER:
        subsets.append((dt, df[df["drift_type"] == dt]))
    subsets.append(("all_drifted", df[df["drift_type"] != "normal"]))
    subsets.append(("overall", df))

    summary_rows = []
    bin_frames = []

    for regime, sub in subsets:
        yt = sub["y_true"].to_numpy(dtype=float)
        yp = sub["y_prob"].to_numpy(dtype=float)
        ypred = sub["y_pred"].to_numpy(dtype=int)

        ece10, mce10, bins10_df = compute_reliability_bins(yt, yp, n_bins=10)
        ece15, mce15, _ = compute_reliability_bins(yt, yp, n_bins=15)
        conf_ece10, conf_mce10 = compute_confidence_ece(yt, yp, ypred, n_bins=10)
        ace20 = compute_adaptive_ece(yt, yp, n_bins=20)
        brier_parts = brier_decomposition(yt, yp, n_bins=10)
        nll = nll_loss(yt, yp)

        # Boundary region calibration: 0.05 <= y_prob <= 0.95
        boundary_mask = (yp >= 0.05) & (yp <= 0.95)
        n_boundary = int(np.sum(boundary_mask))
        brier_boundary = (
            float(np.mean((yp[boundary_mask] - yt[boundary_mask]) ** 2))
            if n_boundary > 0
            else np.nan
        )
        mean_p_boundary = float(np.mean(yp[boundary_mask])) if n_boundary > 0 else np.nan
        emp_p_boundary = float(np.mean(yt[boundary_mask])) if n_boundary > 0 else np.nan

        # Bootstrap CIs for ECE(10) and Brier score
        n = len(yt)
        boot_ece = np.empty(bootstrap_iters, dtype=float)
        boot_brier = np.empty(bootstrap_iters, dtype=float)
        for b in range(bootstrap_iters):
            idx = rng.integers(0, n, size=n)
            yt_b = yt[idx]
            yp_b = yp[idx]
            boot_brier[b] = np.mean((yp_b - yt_b) ** 2)
            # Fast vectorized 10-bin ECE
            bin_ids = np.minimum((yp_b * 10.0).astype(int), 9)
            cnts = np.bincount(bin_ids, minlength=10)
            sum_p = np.bincount(bin_ids, weights=yp_b, minlength=10)
            sum_y = np.bincount(bin_ids, weights=yt_b, minlength=10)
            valid = cnts > 0
            boot_ece[b] = np.sum(np.abs(sum_y[valid] - sum_p[valid])) / n

        bins10_df.insert(0, "regime", regime)
        bin_frames.append(bins10_df)

        summary_rows.append(
            {
                "regime": regime,
                "n_samples": n,
                "failure_rate": float(np.mean(yt)),
                "accuracy": float(np.mean(sub["is_correct"])),
                "error_rate": 1.0 - float(np.mean(sub["is_correct"])),
                "ece_10": ece10,
                "ece_10_ci_low": float(np.percentile(boot_ece, 2.5)),
                "ece_10_ci_high": float(np.percentile(boot_ece, 97.5)),
                "mce_10": mce10,
                "ece_15": ece15,
                "mce_15": mce15,
                "confidence_ece_10": conf_ece10,
                "confidence_mce_10": conf_mce10,
                "adaptive_ece_20": ace20,
                "brier_score": brier_parts["brier_score"],
                "brier_ci_low": float(np.percentile(boot_brier, 2.5)),
                "brier_ci_high": float(np.percentile(boot_brier, 97.5)),
                "brier_reliability": brier_parts["brier_reliability"],
                "brier_resolution": brier_parts["brier_resolution"],
                "brier_uncertainty": brier_parts["brier_uncertainty"],
                "nll_log_loss": nll,
                "n_boundary_samples": n_boundary,
                "brier_boundary": brier_boundary,
                "mean_prob_boundary": mean_p_boundary,
                "empirical_rate_boundary": emp_p_boundary,
                "mean_predictive_entropy": float(sub["predictive_entropy"].mean()),
                "mean_ensemble_uncertainty": float(sub["ensemble_uncertainty"].mean()),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    base = summary_df.loc[summary_df["regime"] == "normal"].iloc[0]
    for col in ["ece_10", "ece_15", "brier_score", "nll_log_loss", "error_rate"]:
        summary_df[f"{col}_delta_vs_normal"] = summary_df[col] - float(base[col])
        summary_df[f"{col}_pct_change_vs_normal"] = (
            100.0 * (summary_df[col] - float(base[col])) / float(base[col])
        )

    return summary_df, pd.concat(bin_frames, ignore_index=True)


def evaluate_posthoc_calibration(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Fit Temperature Scaling & Platt Scaling on normal machines 1..50; evaluate on held-out 51..100."""
    fit_df = df[(df["drift_type"] == "normal") & (df["machineID"] <= 50)]
    eval_df = df[df["machineID"] > 50].copy()

    z_fit = safe_logit(fit_df["y_prob"].to_numpy())
    y_fit = fit_df["y_true"].to_numpy(dtype=float)

    res_temp = minimize(
        lambda t: nll_loss(y_fit, sigmoid(z_fit / t[0])),
        x0=[1.0],
        bounds=[(0.1, 10.0)],
    )
    t_opt = float(res_temp.x[0])

    res_platt = minimize(
        lambda ab: nll_loss(y_fit, sigmoid(ab[0] * z_fit + ab[1])),
        x0=[1.0, 0.0],
    )
    a_opt, b_opt = float(res_platt.x[0]), float(res_platt.x[1])

    eval_df["y_prob_temp"] = sigmoid(safe_logit(eval_df["y_prob"].to_numpy()) / t_opt)
    eval_df["y_prob_platt"] = sigmoid(a_opt * safe_logit(eval_df["y_prob"].to_numpy()) + b_opt)

    rows = []
    for dt in DRIFT_ORDER:
        sub = eval_df[eval_df["drift_type"] == dt]
        yt = sub["y_true"].to_numpy(dtype=float)
        for method, pcol in [
            ("Raw (Uncalibrated)", "y_prob"),
            (f"Temperature Scaling (T={t_opt:.3f})", "y_prob_temp"),
            (f"Platt Scaling (a={a_opt:.3f}, b={b_opt:.3f})", "y_prob_platt"),
        ]:
            yp = sub[pcol].to_numpy(dtype=float)
            ece10, mce10, _ = compute_reliability_bins(yt, yp, n_bins=10)
            brier = float(np.mean((yp - yt) ** 2))
            nll = nll_loss(yt, yp)
            rows.append(
                {
                    "regime": dt,
                    "method": method,
                    "ece_10": ece10,
                    "mce_10": mce10,
                    "brier_score": brier,
                    "nll_log_loss": nll,
                }
            )

    params = {
        "fit_split": "normal & machineID <= 50",
        "eval_split": "machineID > 50 across all regimes",
        "temperature_T": t_opt,
        "platt_a": a_opt,
        "platt_b": b_opt,
    }
    return pd.DataFrame(rows), params, eval_df


def plot_uncertainty_vs_errors(
    df: pd.DataFrame, u_metrics: pd.DataFrame, thresh_df: pd.DataFrame, out_dir: Path
) -> None:
    """Figure 1: Uncertainty vs. Prediction Errors across regimes and metrics."""
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#444444"})
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=200)

    # Panel A: Correct vs Error uncertainty (box/log scale)
    ax = axes[0]
    err_mask = ~df["is_correct"].to_numpy()
    data_groups = [
        df.loc[~err_mask, "predictive_entropy"].to_numpy(),
        df.loc[err_mask, "predictive_entropy"].to_numpy(),
        df.loc[~err_mask, "ensemble_uncertainty"].to_numpy(),
        df.loc[err_mask, "ensemble_uncertainty"].to_numpy(),
    ]
    positions = [1, 1.7, 3, 3.7]
    colors = ["#4c78a8", "#e45756", "#4c78a8", "#e45756"]
    bp = ax.boxplot(
        data_groups,
        positions=positions,
        widths=0.5,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
        medianprops={"color": "#111111", "linewidth": 1.8},
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    # Overlay means as diamonds
    for pos, arr in zip(positions, data_groups):
        ax.scatter([pos], [np.mean(arr)], marker="D", color="#ffd700", edgecolor="#111111", s=45, zorder=5)

    ax.set_yscale("log")
    ax.set_ylim(3e-8, 3.0)
    ax.set_xticks([1.35, 3.35])
    ax.set_xticklabels(["Predictive Entropy\n(AUROC = 0.9984)", "Ensemble Uncertainty\n(AUROC = 0.9993)"])
    ax.set_ylabel("Uncertainty Value (log scale)")
    ax.set_title("(a) Uncertainty: Correct vs. Error Predictions")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_handles = [
        Patch(facecolor="#4c78a8", alpha=0.75, label="Correct (n=585,535)"),
        Patch(facecolor="#e45756", alpha=0.75, label="Error (n=65)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#ffd700", markeredgecolor="#111111", markersize=7, label="Mean"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, fontsize=8.5)

    # Panel B: Selective Error Capture Curve (% of predictions flagged vs % of errors caught)
    ax = axes[1]
    for ucol, label, color, ls in [
        ("ensemble_uncertainty", "Ensemble Uncertainty (AUPRC=0.1555)", "#2ca02c", "-"),
        ("predictive_entropy", "Predictive Entropy (AUPRC=0.0359)", "#1f77b4", "--"),
    ]:
        sub_t = thresh_df[thresh_df["uncertainty_metric"] == ucol].sort_values("flagged_pct")
        ax.plot(
            sub_t["flagged_pct"],
            sub_t["error_recall_pct"],
            marker="o",
            markersize=4.5,
            linewidth=2.2,
            linestyle=ls,
            color=color,
            label=label,
        )
    ax.plot([0, 2.0], [0, 2.0], linestyle=":", color="#888888", label="Random Baseline")
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Flagged Predictions (% of Total Traffic)")
    ax.set_ylabel("Prediction Errors Captured (% Recall)")
    ax.set_title("(b) Error Capture via Uncertainty Thresholding")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Panel C: Error-Detection AUPRC across drift regimes
    ax = axes[2]
    regimes = DRIFT_ORDER
    x = np.arange(len(regimes))
    width = 0.36
    pe_vals = [
        float(
            u_metrics.loc[
                (u_metrics["regime"] == r) & (u_metrics["uncertainty_metric"] == "predictive_entropy"),
                "error_auprc",
            ].iloc[0]
        )
        for r in regimes
    ]
    eu_vals = [
        float(
            u_metrics.loc[
                (u_metrics["regime"] == r) & (u_metrics["uncertainty_metric"] == "ensemble_uncertainty"),
                "error_auprc",
            ].iloc[0]
        )
        for r in regimes
    ]
    b1 = ax.bar(x - width / 2, pe_vals, width, label="Predictive Entropy", color="#1f77b4", alpha=0.85)
    b2 = ax.bar(x + width / 2, eu_vals, width, label="Ensemble Uncertainty", color="#2ca02c", alpha=0.85)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([DRIFT_LABELS[r].replace(" (Baseline)", "\n(Baseline)") for r in regimes], fontsize=8.5)
    ax.set_ylim(0, max(eu_vals) * 1.22)
    ax.set_ylabel("Error-Detection AUPRC")
    ax.set_title("(c) Error-Detection AUPRC Across Drift Regimes")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("Uncertainty–Error Relationship Evaluation (Student 3)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_uncertainty_vs_errors.png", bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagrams_grid(
    bins_df: pd.DataFrame, cal_df: pd.DataFrame, out_dir: Path
) -> None:
    """Figure 2: 2x2 Reliability Diagrams with bin sample counts for Normal vs. Drifted regimes."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 10.5), dpi=200)
    axes_flat = axes.ravel()

    for ax, regime in zip(axes_flat, DRIFT_ORDER):
        sub_b = bins_df[bins_df["regime"] == regime].copy()
        row_c = cal_df[cal_df["regime"] == regime].iloc[0]

        centers = sub_b["bin_center"].to_numpy()
        mean_p = sub_b["mean_predicted_prob"].to_numpy()
        emp_f = sub_b["empirical_failure_rate"].to_numpy()
        counts = sub_b["count"].to_numpy()
        valid = counts > 0

        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], linestyle="--", color="#222222", linewidth=1.3, label="Perfect Calibration")

        # Draw bars for empirical failure rate and shaded calibration gap
        width = 0.082
        ax.bar(
            centers[valid],
            emp_f[valid],
            width=width,
            color=DRIFT_COLORS[regime],
            alpha=0.72,
            edgecolor="#222222",
            linewidth=0.7,
            label="Empirical Failure Rate",
            zorder=3,
        )
        # Gap bars between emp_f and mean_p
        for c, mp, ef in zip(centers[valid], mean_p[valid], emp_f[valid]):
            gap_col = "#d62728" if mp > ef else "#1f77b4"
            low, high = min(mp, ef), max(mp, ef)
            if high - low > 0.005:
                ax.bar(
                    c,
                    high - low,
                    bottom=low,
                    width=width,
                    color=gap_col,
                    alpha=0.22,
                    hatch="///",
                    edgecolor=gap_col,
                    linewidth=0.6,
                    zorder=2,
                )

        ax.plot(
            mean_p[valid],
            emp_f[valid],
            marker="o",
            color="#111111",
            linewidth=1.5,
            markersize=5,
            label="Reliability Curve",
            zorder=4,
        )

        # Twin axis for log sample count per bin
        ax2 = ax.twinx()
        ax2.plot(
            centers[valid],
            counts[valid],
            color="#666666",
            linestyle=":",
            marker="s",
            markersize=3.5,
            alpha=0.8,
            label="Bin Count (log)",
        )
        ax2.set_yscale("log")
        ax2.set_ylim(1, 5e5)
        ax2.set_ylabel("Samples per Bin (log scale)", color="#555555", fontsize=8.5)
        ax2.tick_params(axis="y", labelcolor="#555555", labelsize=8)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Predicted Failure Probability ($\\hat{p}$)")
        ax.set_ylabel("Empirical Failure Frequency")
        ax.set_title(
            f"{DRIFT_LABELS[regime]}\n"
            f"ECE(10)={row_c['ece_10']:.6f} | MCE={row_c['mce_10']:.3f} | Brier={row_c['brier_score']:.6f}",
            fontsize=10.5,
        )
        ax.grid(True, linestyle="--", alpha=0.3)

        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, frameon=True)

    fig.suptitle(
        "Reliability Diagrams Before and After Controlled Sensor Drift",
        fontsize=13.5,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_reliability_diagrams_before_after_drift.png", bbox_inches="tight")
    plt.close(fig)


def plot_drift_comparison(bins_df: pd.DataFrame, cal_df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 3: Overlaid Reliability Curves + Calibration Degradation Before vs. After Drift."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), dpi=200)

    # Panel A: Overlaid reliability curves
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#111111", linewidth=1.4, label="Ideal Calibration")
    for regime in DRIFT_ORDER:
        sub_b = bins_df[(bins_df["regime"] == regime) & (bins_df["count"] > 0)]
        ax.plot(
            sub_b["mean_predicted_prob"],
            sub_b["empirical_failure_rate"],
            marker="o",
            markersize=5.5,
            linewidth=2.0,
            color=DRIFT_COLORS[regime],
            label=DRIFT_LABELS[regime],
        )
    ax.fill_between([0.1, 0.9], [0.1, 0.9], [0.0, 0.0], color="#d62728", alpha=0.05)
    ax.text(0.55, 0.22, "Overconfident Region\n(Empirical < Predicted)", fontsize=9, color="#a81d1d", ha="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean Predicted Failure Probability")
    ax.set_ylabel("Empirical Failure Rate")
    ax.set_title("(a) Reliability Curves: Normal vs. Controlled Sensor Drift")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    # Panel B: Relative % degradation vs Normal across metrics
    ax = axes[1]
    drifted = ["mean_shift", "variance_shift", "combined_shift"]
    x = np.arange(len(drifted))
    width = 0.25
    metrics = [
        ("ece_10_pct_change_vs_normal", "ECE (10-bin)", "#1f77b4"),
        ("brier_score_pct_change_vs_normal", "Brier Score", "#ff7f0e"),
        ("nll_log_loss_pct_change_vs_normal", "Log Loss (NLL)", "#d62728"),
    ]
    for idx, (col, label, color) in enumerate(metrics):
        vals = [float(cal_df.loc[cal_df["regime"] == r, col].iloc[0]) for r in drifted]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=label, color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 3 if h >= 0 else -11
            ax.annotate(
                f"{h:+.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=8.2,
                fontweight="bold",
            )

    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([DRIFT_LABELS[r] for r in drifted])
    ax.set_ylabel("Relative Change vs. Normal Baseline (%)")
    ax.set_title("(b) Calibration Degradation Under Sensor Drift")
    ax.set_ylim(-15, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    fig.suptitle("Calibration Impact of Controlled Sensor Drift (Student 3)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_reliability_overlay_and_calibration_drift.png", bbox_inches="tight")
    plt.close(fig)


def plot_posthoc_calibration(
    posthoc_df: pd.DataFrame, eval_df: pd.DataFrame, params: dict[str, Any], out_dir: Path
) -> None:
    """Figure 4: Out-of-sample Post-Hoc Calibration (Temperature vs Platt Scaling)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=200)

    # Panel A: Reliability curve on held-out Normal + Combined Shift (Raw vs Platt)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#111111", linewidth=1.3, label="Perfect Calibration")
    combos = [
        ("normal", "y_prob", "Normal — Raw", "#1f77b4", "--"),
        ("normal", "y_prob_platt", "Normal — Platt Scaled", "#1f77b4", "-"),
        ("combined_shift", "y_prob", "Combined Shift — Raw", "#d62728", "--"),
        ("combined_shift", "y_prob_platt", "Combined Shift — Platt Scaled", "#d62728", "-"),
    ]
    for regime, pcol, label, color, ls in combos:
        sub = eval_df[eval_df["drift_type"] == regime]
        _, _, bdf = compute_reliability_bins(sub["y_true"].to_numpy(), sub[pcol].to_numpy(), n_bins=10)
        bdf = bdf[bdf["count"] > 0]
        ax.plot(
            bdf["mean_predicted_prob"],
            bdf["empirical_failure_rate"],
            marker="o",
            markersize=5,
            linewidth=2.0,
            linestyle=ls,
            color=color,
            label=label,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Mean Predicted Failure Probability")
    ax.set_ylabel("Empirical Failure Rate")
    ax.set_title(
        f"(a) Held-Out Reliability (Machines 51–100)\nPlatt Fit on Normal (1–50): a={params['platt_a']:.2f}, b={params['platt_b']:.2f}"
    )
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Panel B: ECE(10) & Brier comparison across regimes (scaled in 1e-4 for clarity)
    ax = axes[1]
    regimes = DRIFT_ORDER
    x = np.arange(len(regimes))
    width = 0.25
    methods = posthoc_df["method"].unique().tolist()
    m_colors = ["#7f7f7f", "#ff7f0e", "#2ca02c"]
    for idx, (method, col) in enumerate(zip(methods, m_colors)):
        vals = [
            float(posthoc_df.loc[(posthoc_df["regime"] == r) & (posthoc_df["method"] == method), "ece_10"].iloc[0]) * 1e4
            for r in regimes
        ]
        bars = ax.bar(x + (idx - 1) * width, vals, width, label=method, color=col, alpha=0.88)
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([DRIFT_LABELS[r].replace(" (Baseline)", "\n(Baseline)") for r in regimes], fontsize=8.5)
    ax.set_ylabel("Expected Calibration Error, ECE-10 ($\\times 10^{-4}$)")
    ax.set_title("(b) Out-of-Sample ECE Before vs. After Post-Hoc Calibration")
    ax.set_ylim(0, posthoc_df["ece_10"].max() * 1e4 * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True, fontsize=8.0)

    fig.suptitle("Post-Hoc Failure Prediction Calibration Evaluation (Student 3)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_posthoc_calibration_comparison.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    local_input = script_dir / "student_handoff_inputs.csv"
    exported_input = project_root / "results" / "student_handoff_inputs.csv"
    input_csv = local_input if local_input.is_file() else exported_input
    if not input_csv.is_file():
        raise FileNotFoundError(
            "Prediction handoff not found. Run "
            "`python -m src.uncertainty.export_student_handoff` first."
        )

    out_dir = script_dir / "outputs"
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {input_csv} ...")
    df = pd.read_csv(input_csv)

    # 1. Uncertainty vs. Prediction Errors
    print("Evaluating uncertainty vs. prediction errors ...")
    u_metrics_df, thresh_df = evaluate_uncertainty_vs_errors(df)
    u_metrics_df.to_csv(out_dir / "uncertainty_error_metrics.csv", index=False)
    thresh_df.to_csv(out_dir / "uncertainty_threshold_capture.csv", index=False)

    # 2. Calibration Metrics (ECE, MCE, ACE, Brier, NLL) Before vs After Drift
    print("Evaluating calibration metrics before and after drift ...")
    cal_df, bins_df = evaluate_calibration_by_drift(df, bootstrap_iters=400, seed=42)
    cal_df.to_csv(out_dir / "calibration_before_after_drift.csv", index=False)
    bins_df.to_csv(out_dir / "reliability_bins_by_drift.csv", index=False)

    # 3. Post-Hoc Calibration Experiment (Temperature & Platt Scaling)
    print("Running out-of-sample post-hoc calibration (Temperature & Platt Scaling) ...")
    posthoc_df, posthoc_params, eval_df = evaluate_posthoc_calibration(df)
    posthoc_df.to_csv(out_dir / "posthoc_calibration_comparison.csv", index=False)

    # 4. Generate Figures
    print("Generating figures ...")
    plot_uncertainty_vs_errors(df, u_metrics_df, thresh_df, fig_dir)
    plot_reliability_diagrams_grid(bins_df, cal_df, fig_dir)
    plot_drift_comparison(bins_df, cal_df, fig_dir)
    plot_posthoc_calibration(posthoc_df, eval_df, posthoc_params, fig_dir)

    # 5. Export consolidated JSON summary (ready for Student 4 dashboard integration)
    summary_payload = {
        "dataset": {
            "source_file": input_csv.name,
            "total_rows": int(len(df)),
            "unique_machines": int(df["machineID"].nunique()),
            "datetime_start": str(df["datetime"].min()),
            "datetime_end": str(df["datetime"].max()),
            "failure_rate": float(df["y_true"].mean()),
            "overall_error_count": int((~df["is_correct"]).sum()),
            "overall_error_rate": float((~df["is_correct"]).mean()),
        },
        "calibration_by_regime": cal_df.to_dict(orient="records"),
        "uncertainty_vs_errors": u_metrics_df.to_dict(orient="records"),
        "posthoc_calibration": {
            "params": posthoc_params,
            "results": posthoc_df.to_dict(orient="records"),
        },
    }
    with open(out_dir / "student3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("Done! Outputs written to:", out_dir)


if __name__ == "__main__":
    main()
