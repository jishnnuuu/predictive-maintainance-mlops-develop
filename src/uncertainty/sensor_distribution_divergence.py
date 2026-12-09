"""KL / Jensen-Shannon analysis for the predictive-maintenance project.

Run from the project root:
    python -m src.uncertainty.sensor_distribution_divergence

Or place this file at src/uncertainty/sensor_distribution_divergence.py.

The script compares matched original and modified observations:
  * Gaussian perturbations: original validation telemetry vs noisy copies.
  * Synthetic drift: original test telemetry vs shifted test telemetry.

It reproduces the perturbation RNG order used by perturbation.py:
  one RNG per (seed, strength), then K consecutive draws over telemetry_context.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Project paths (run from repository root)
DATA_PATH = Path("data/processed/machine_hourly.csv")
RESULTS_DIR = Path("results/distribution_shift")

SENSORS = ["volt", "rotate", "pressure", "vibration"]
KEYS = ["machineID", "datetime"]
STRENGTHS = [0.05, 0.10, 0.20, 0.30]
SEEDS = [7, 21, 42]
K = 10

TRAIN_END = pd.Timestamp("2015-09-01 00:00:00")
VALIDATION_START = pd.Timestamp("2015-09-01 00:00:00")
VALIDATION_END = pd.Timestamp("2015-11-01 00:00:00")
TEST_START = pd.Timestamp("2015-11-01 00:00:00")
TEST_END = pd.Timestamp("2016-01-01 00:00:00")

N_BINS = 100
PSEUDOCOUNT = 1.0


def probabilities(counts):
    counts = np.asarray(counts, dtype=np.float64) + PSEUDOCOUNT
    return counts / counts.sum()


def divergence(p_counts, q_counts):
    """KL(P||Q) in nats and JSD(P,Q) in bits."""
    p = probabilities(p_counts)
    q = probabilities(q_counts)
    m = 0.5 * (p + q)
    kl = np.sum(p * np.log(p / q))
    jsd = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(q * np.log2(q / m))
    return float(kl), float(jsd)


def hist_counts(values, edges):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return np.histogram(values, bins=edges)[0]


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. Run this script from your project root."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    telemetry = pd.read_csv(DATA_PATH, parse_dates=["datetime"])
    missing = set(KEYS + SENSORS) - set(telemetry.columns)
    if missing:
        raise ValueError(f"Missing columns in machine_hourly.csv: {sorted(missing)}")

    # Preserve CSV row order: perturbation.py draws RNG noise in this exact order.
    train = telemetry[telemetry.datetime < TRAIN_END]
    val = telemetry[(telemetry.datetime >= VALIDATION_START) & (telemetry.datetime < VALIDATION_END)]
    test = telemetry[(telemetry.datetime >= TEST_START) & (telemetry.datetime < TEST_END)]
    # Include the same 47 hours of context used by the feature-rebuilding experiment.
    context_start = VALIDATION_START - pd.Timedelta(hours=47)
    val_context = telemetry[(telemetry.datetime >= context_start) & (telemetry.datetime < VALIDATION_END)].copy()

    if val.empty or test.empty or train.empty:
        raise ValueError("One of train/validation/test periods is empty; check date boundaries.")

    sensor_stds = train[SENSORS].std(ddof=0)
    sensor_means = train[SENSORS].mean()
    print("Training sensor means:\n", sensor_means)
    print("\nTraining sensor standard deviations:\n", sensor_stds)
    print(f"\nValidation rows: {len(val):,}; test rows: {len(test):,}; context rows: {len(val_context):,}")

    # Build common histogram edges per sensor. Edges cover original values,
    # the largest Gaussian perturbation (with a generous 6-sigma margin),
    # and the synthetic vibration drift values.
    edges_by_sensor = {}
    for sensor in SENSORS:
        pieces = [val[sensor].to_numpy(), test[sensor].to_numpy()]
        std = float(sensor_stds[sensor])
        pieces += [
            val[sensor].to_numpy() - 6 * 0.30 * std,
            val[sensor].to_numpy() + 6 * 0.30 * std,
        ]
        if sensor == "vibration":
            x = test[sensor].to_numpy(dtype=float)
            mu = float(sensor_means[sensor])
            pieces += [x + 0.5 * std, mu + 1.5 * (x - mu)]
            combined = mu + 1.5 * ((x + 0.5 * std) - mu)
            pieces += [combined]
        all_values = np.concatenate(pieces)
        lo, hi = np.nanmin(all_values), np.nanmax(all_values)
        pad = max((hi - lo) * 1e-6, 1e-9)
        edges_by_sensor[sensor] = np.linspace(lo - pad, hi + pad, N_BINS + 1)

    rows = []
    plot_data = {}

    # ---------------- Gaussian perturbation analysis ----------------
    # P is the original validation distribution. Q pools the K perturbed
    # validation copies for one seed/strength. The random draw is generated
    # over the full context in the same row order as perturbation.py, then
    # restricted to the validation timestamps.
    val_keys = pd.MultiIndex.from_frame(val[KEYS])
    context_keys = pd.MultiIndex.from_frame(val_context[KEYS])
    val_mask = context_keys.isin(val_keys)
    original_val_by_sensor = {
        s: val.set_index(KEYS)[s].to_numpy(dtype=float) for s in SENSORS
    }

    for seed in SEEDS:
        for strength in STRENGTHS:
            rng = np.random.default_rng(seed)
            q_hist = {s: np.zeros(N_BINS, dtype=np.int64) for s in SENSORS}
            q_values_for_plot = {s: [] for s in SENSORS}
            for _ in range(K):
                noise = rng.normal(
                    loc=0.0,
                    scale=(strength * sensor_stds[SENSORS].to_numpy()),
                    size=(len(val_context), len(SENSORS)),
                )
                noisy = val_context[SENSORS].to_numpy(dtype=float) + noise
                noisy_val = noisy[val_mask]
                for j, sensor in enumerate(SENSORS):
                    vals = noisy_val[:, j]
                    q_hist[sensor] += hist_counts(vals, edges_by_sensor[sensor])
                    q_values_for_plot[sensor].append(vals)

            for sensor in SENSORS:
                p_hist = hist_counts(original_val_by_sensor[sensor], edges_by_sensor[sensor])
                kl, jsd = divergence(p_hist, q_hist[sensor])
                rows.append({
                    "experiment": "gaussian_perturbation",
                    "scenario": "gaussian_noise",
                    "sensor": sensor,
                    "strength": strength,
                    "seed": seed,
                    "K": K,
                    "reference_period": "validation_original",
                    "modified_period": "validation_perturbed",
                    "KL_original_to_modified_nats": kl,
                    "JSD_bits": jsd,
                })
                if seed == SEEDS[0]:
                    plot_data[("gaussian", strength, sensor)] = (
                        original_val_by_sensor[sensor],
                        np.concatenate(q_values_for_plot[sensor]),
                        edges_by_sensor[sensor],
                    )

    # ---------------- Synthetic drift analysis ----------------
    # Compare the same original test observations against each transformed
    # copy. The drift experiment modifies vibration only; other sensors are
    # retained unchanged and should have divergence ~0 (up to smoothing).
    drift_scenarios = {
        "normal": lambda x, mu, sd: x,
        "mean_shift": lambda x, mu, sd: x + 0.5 * sd,
        "variance_shift": lambda x, mu, sd: mu + 1.5 * (x - mu),
        "combined_shift": lambda x, mu, sd: mu + 1.5 * ((x + 0.5 * sd) - mu),
    }

    for scenario, transform in drift_scenarios.items():
        for sensor in SENSORS:
            original = test[sensor].to_numpy(dtype=float)
            if sensor == "vibration":
                modified = transform(
                    original,
                    float(sensor_means[sensor]),
                    float(sensor_stds[sensor]),
                )
            else:
                modified = original.copy()
            edges = edges_by_sensor[sensor]
            kl, jsd = divergence(hist_counts(original, edges), hist_counts(modified, edges))
            rows.append({
                "experiment": "synthetic_drift",
                "scenario": scenario,
                "sensor": sensor,
                "strength": np.nan,
                "seed": np.nan,
                "K": 1,
                "reference_period": "test_original",
                "modified_period": "test_modified",
                "KL_original_to_modified_nats": kl,
                "JSD_bits": jsd,
            })
            if sensor == "vibration":
                plot_data[("drift", scenario, sensor)] = (original, modified, edges)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "sensor_distribution_divergence.csv", index=False)

    # Mean and standard deviation across the three perturbation seeds.
    perturbation_summary = (
        results[results.experiment == "gaussian_perturbation"]
        .groupby(["sensor", "strength"])[["KL_original_to_modified_nats", "JSD_bits"]]
        .agg(["mean", "std"])
    )
    perturbation_summary.columns = [f"{metric}_{stat}" for metric, stat in perturbation_summary.columns]
    perturbation_summary.reset_index().to_csv(
        RESULTS_DIR / "gaussian_divergence_seed_summary.csv", index=False
    )

    # Plots: density overlays for each sensor/strength and each drift scenario.
    for key, (original, modified, edges) in plot_data.items():
        kind, setting, sensor = key
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(original, bins=edges, density=True, alpha=0.45, label="Original")
        ax.hist(modified, bins=edges, density=True, alpha=0.45, label="Modified")
        ax.set_title(f"{sensor}: {kind} — {setting}")
        ax.set_xlabel(sensor)
        ax.set_ylabel("Density")
        ax.legend()
        fig.tight_layout()
        safe_setting = str(setting).replace(".", "p")
        fig.savefig(RESULTS_DIR / f"distribution_{kind}_{sensor}_{safe_setting}.png", dpi=160)
        plt.close(fig)

    print("\nSaved:")
    print(" -", RESULTS_DIR / "sensor_distribution_divergence.csv")
    print(" -", RESULTS_DIR / "gaussian_divergence_seed_summary.csv")
    print(" - distribution overlay PNGs in", RESULTS_DIR)
    print("\nGaussian perturbation summary (mean ± std across seeds):")
    print(perturbation_summary.reset_index().to_string(index=False))
    print("\nSynthetic drift results:")
    drift_table = results[results.experiment == "synthetic_drift"]
    print(drift_table[["scenario", "sensor", "KL_original_to_modified_nats", "JSD_bits"]].to_string(index=False))


if __name__ == "__main__":
    main()
