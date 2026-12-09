"""
Export the columns needed by the uncertainty-analysis teammate.

Run from the project root:
    python -m src.uncertainty.export_student_handoff

Expected input:
    results/drift_test_scores.csv

Output:
    results/student_handoff_inputs.csv
"""

from pathlib import Path
import pandas as pd


def find_project_root() -> Path:
    """Find the project directory whether this file is run as a module or directly."""
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[2],  # project root if file is in src/uncertainty/
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parents[1],
    ]
    for candidate in candidates:
        if (candidate / "results" / "drift_test_scores.csv").is_file():
            return candidate
    searched = "\\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find results/drift_test_scores.csv. "
        "Run this from the project root or place the script in src/uncertainty/. "
        f"Directories checked:\\n{searched}"
    )


def main() -> None:
    project_root = find_project_root()
    input_path = project_root / "results" / "drift_test_scores.csv"
    output_path = project_root / "results" / "student_handoff_inputs.csv"

    df = pd.read_csv(input_path)
    print(f"Loaded: {input_path}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {list(df.columns)}")

    # Exact mapping based on the current drift_test_scores.csv schema.
    column_mapping = {
        "y_true": "failure_next_24h",
        "y_pred": "baseline_prediction",
        "y_prob": "baseline_probability",
        "predictive_entropy": "u_entropy",
        "ensemble_uncertainty": "u_ensemble",
        "drift_type": "scenario",
    }

    missing = [source for source in column_mapping.values() if source not in df.columns]
    if missing:
        raise KeyError(
            f"Missing expected source column(s): {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    output = pd.DataFrame({
        target: df[source]
        for target, source in column_mapping.items()
    })

    # Keep identifiers as useful context for per-machine / per-scenario analysis.
    for optional_col in ("machineID", "datetime"):
        if optional_col in df.columns:
            output.insert(0, optional_col, df[optional_col])

    # Helpful derived flag; the six requested columns remain unchanged.
    output["is_correct"] = (
        output["y_true"].astype(int) == output["y_pred"].astype(int)
    )

    output.to_csv(output_path, index=False)

    print("\\nColumn mapping:")
    for target, source in column_mapping.items():
        print(f"  {target:<24} <- {source}")

    print(f"\\nSaved: {output_path}")
    print(f"Output rows: {len(output):,}")
    print(f"Output columns: {list(output.columns)}")
    print("\\nDrift scenarios:")
    print(output["drift_type"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
