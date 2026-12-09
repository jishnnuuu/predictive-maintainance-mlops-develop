"""
Create presentation-ready synthetic vibration drift figures.

Run from the project root:
    python plot_combined_drift_results.py

The script writes three PNG files to:
    results/distribution_shift/

It uses the combined drift metrics reported by the experiment.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------
# Output directory
# ---------------------------------------------------------------------
OUTPUT_DIR = Path("results/distribution_shift")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SCENARIOS = ["Normal", "Mean Shift", "Variance Shift", "Combined Shift"]

# ---------------------------------------------------------------------
# Results from combined_drift_distribution_uncertainty.csv / summary
# ---------------------------------------------------------------------
AUPRC = {
    "Predictive entropy": [0.035687, 0.046522, 0.032334, 0.043321],
    "Perturbation vote entropy": [0.396226, 0.400387, 0.390936, 0.279106],
    "Probability standard deviation": [0.669633, 0.524466, 0.643195, 0.466309],
    "Ensemble disagreement": [0.274945, 0.248948, 0.187554, 0.087995],
}

AUROC = {
    "Predictive entropy": [0.998417, 0.998537, 0.998397, 0.998039],
    "Perturbation vote entropy": [0.833305, 0.861064, 0.846127, 0.818116],
    "Probability standard deviation": [0.999419, 0.999261, 0.999441, 0.999399],
    "Ensemble disagreement": [0.999812, 0.999419, 0.999627, 0.998287],
}

ERROR_COUNTS = [12, 18, 13, 22]


def plot_grouped_metrics(
    metric_data,
    title,
    ylabel,
    output_filename,
    y_limits,
    decimals,
    legend_below=False,
):
    """Plot grouped bars with numerical value labels."""
    method_names = list(metric_data.keys())
    x = np.arange(len(SCENARIOS))
    bar_width = 0.19
    offsets = (np.arange(len(method_names)) - (len(method_names) - 1) / 2) * bar_width

    fig, ax = plt.subplots(figsize=(13, 7))

    for i, method in enumerate(method_names):
        values = metric_data[method]
        bars = ax.bar(
            x + offsets[i],
            values,
            width=bar_width,
            label=method,
        )

        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.{decimals}f}",
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=90,
                clip_on=False,
            )

    ax.set_title(title, fontsize=16, pad=16)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS, fontsize=11)
    ax.set_ylim(*y_limits)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    if legend_below:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.13),
            ncol=2,
            fontsize=9,
            frameon=True,
        )
        fig.subplots_adjust(bottom=0.23, top=0.88)
    else:
        ax.legend(loc="upper right", fontsize=9, frameon=True)
        fig.tight_layout()

    output_path = OUTPUT_DIR / output_filename
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def plot_error_counts():
    """Plot the number of incorrect baseline predictions per scenario."""
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(SCENARIOS, ERROR_COUNTS)

    for bar, count in zip(bars, ERROR_COUNTS):
        ax.annotate(
            str(count),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title("Baseline errors under synthetic vibration drift", fontsize=16, pad=14)
    ax.set_ylabel("Number of incorrect predictions", fontsize=12)
    ax.set_ylim(0, 25)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()

    output_path = OUTPUT_DIR / "combined_drift_performance_labeled.png"
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


def main():
    plot_grouped_metrics(
        metric_data=AUPRC,
        title="Error-detection AUPRC under synthetic vibration drift",
        ylabel="AUPRC",
        output_filename="combined_drift_auprc_labeled.png",
        y_limits=(0, 0.78),
        decimals=3,
    )

    plot_grouped_metrics(
        metric_data=AUROC,
        title="Error-detection AUROC under synthetic vibration drift",
        ylabel="AUROC (zoomed axis: 0.80–1.00)",
        output_filename="combined_drift_auroc_labeled.png",
        # Extra headroom keeps the vertical labels inside the figure.
        y_limits=(0.80, 1.045),
        decimals=4,
        legend_below=True,
    )

    plot_error_counts()


if __name__ == "__main__":
    main()
