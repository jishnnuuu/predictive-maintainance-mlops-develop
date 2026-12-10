"""Core statistical drift, uncertainty, and calibration metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence


def calculate_predictive_entropy(probability: float) -> float:
    """Calculate normalized binary predictive entropy in [0.0, 1.0].

    Matches the formula used in ``src/uncertainty/entropy.py``:
        0.0 = completely confident
        1.0 = maximally uncertain (p = 0.5)
    """
    eps = 1e-12
    p = min(max(float(probability), eps), 1.0 - eps)
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)) / math.log(2.0))


def _smoothed_distribution(counts: Sequence[float], pseudocount: float) -> list[float]:
    smoothed = [float(c) + pseudocount for c in counts]
    total = sum(smoothed)
    if total <= 0.0:
        n = len(counts)
        return [1.0 / n] * n if n > 0 else []
    return [val / total for val in smoothed]


def calculate_psi(
    reference_probs: Sequence[float],
    current_counts: Sequence[float],
    pseudocount: float = 0.5,
) -> float:
    """Compute Population Stability Index (PSI) between reference proportions and current counts.

    PSI = sum_i (Q_i - P_i) * ln(Q_i / P_i)
    Standard interpretation:
        < 0.10 : No significant population shift
        0.10 - 0.25 : Moderate drift (Warning)
        >= 0.25 : Significant drift (Critical)
    """
    if len(reference_probs) != len(current_counts) or not reference_probs:
        raise ValueError("reference_probs and current_counts must be non-empty and equal length.")

    ref_sum = sum(reference_probs)
    p = [max(float(x) / ref_sum, 1e-9) for x in reference_probs]
    q = _smoothed_distribution(current_counts, pseudocount=pseudocount)
    psi = sum((qi - pi) * math.log(qi / pi) for pi, qi in zip(p, q))
    return float(max(0.0, psi))


def calculate_kl_and_jsd(
    reference_probs: Sequence[float],
    current_counts: Sequence[float],
    pseudocount: float = 0.5,
) -> tuple[float, float]:
    """Compute KL(P || Q) in nats and Jensen-Shannon Divergence JSD(P, Q) in bits."""
    if len(reference_probs) != len(current_counts) or not reference_probs:
        raise ValueError("reference_probs and current_counts must be non-empty and equal length.")

    ref_sum = sum(reference_probs)
    p = [max(float(x) / ref_sum, 1e-9) for x in reference_probs]
    q = _smoothed_distribution(current_counts, pseudocount=pseudocount)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

    kl = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    jsd = 0.5 * sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m)) + 0.5 * sum(
        qi * math.log2(qi / mi) for qi, mi in zip(q, m)
    )
    return float(max(0.0, kl)), float(max(0.0, jsd))


def safe_logit(probability: float, eps: float = 1e-12) -> float:
    """Compute numerically stable logit ln(p / (1 - p))."""
    p = min(max(float(probability), eps), 1.0 - eps)
    return float(math.log(p / (1.0 - p)))


def sigmoid(z: float) -> float:
    """Compute numerically stable logistic sigmoid."""
    z_clipped = min(max(float(z), -50.0), 50.0)
    return float(1.0 / (1.0 + math.exp(-z_clipped)))


def apply_platt_scaling(probability: float, a: float = 1.0, b: float = 0.0) -> float:
    """Apply post-hoc Platt scaling: sigma(a * logit(p) + b)."""
    return sigmoid(a * safe_logit(probability) + b)


def apply_temperature_scaling(probability: float, temperature: float = 1.0) -> float:
    """Apply post-hoc Temperature scaling: sigma(logit(p) / T)."""
    t = max(float(temperature), 1e-3)
    return sigmoid(safe_logit(probability) / t)


def compute_calibration_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> dict[str, object]:
    """Compute ECE, MCE, Brier score, NLL, and reliability bin summary."""
    n = len(y_true)
    if n == 0 or len(y_prob) != n:
        return {
            "count": 0,
            "ece": 0.0,
            "mce": 0.0,
            "brier_score": 0.0,
            "nll_log_loss": 0.0,
            "bins": [],
        }

    bins_counts = [0] * n_bins
    bins_prob_sum = [0.0] * n_bins
    bins_true_sum = [0.0] * n_bins
    brier_sum = 0.0
    nll_sum = 0.0
    eps = 1e-12

    for yt_raw, yp_raw in zip(y_true, y_prob):
        yt = int(yt_raw)
        yp = min(max(float(yp_raw), 0.0), 1.0)
        yp_clip = min(max(yp, eps), 1.0 - eps)

        brier_sum += (yp - yt) ** 2
        nll_sum -= yt * math.log(yp_clip) + (1 - yt) * math.log(1.0 - yp_clip)

        idx = min(int(yp * n_bins), n_bins - 1)
        bins_counts[idx] += 1
        bins_prob_sum[idx] += yp
        bins_true_sum[idx] += yt

    ece = 0.0
    mce = 0.0
    bin_rows = []
    for i in range(n_bins):
        lo = i / n_bins
        hi = (i + 1) / n_bins
        cnt = bins_counts[i]
        if cnt > 0:
            mean_p = bins_prob_sum[i] / cnt
            emp_f = bins_true_sum[i] / cnt
            gap = abs(emp_f - mean_p)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            mean_p = None
            emp_f = None
            gap = None
        bin_rows.append(
            {
                "bin_idx": i,
                "bin_lower": round(lo, 4),
                "bin_upper": round(hi, 4),
                "bin_center": round(0.5 * (lo + hi), 4),
                "count": cnt,
                "mean_predicted_prob": mean_p,
                "empirical_failure_rate": emp_f,
                "abs_calibration_gap": gap,
            }
        )

    return {
        "count": n,
        "ece": float(ece),
        "mce": float(mce),
        "brier_score": float(brier_sum / n),
        "nll_log_loss": float(nll_sum / n),
        "bins": bin_rows,
    }
