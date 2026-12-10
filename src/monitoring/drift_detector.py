"""Sliding-window sensor drift detector using PSI, KL divergence, and JSD."""

from __future__ import annotations

import json
import math
import random
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from src.monitoring.metrics import calculate_kl_and_jsd, calculate_psi

SENSORS: tuple[str, ...] = ("volt", "rotate", "pressure", "vibration")

# Standard normal deciles yield 10 equal-probability (10%) reference bins.
Z_DECILES: tuple[float, ...] = (
    -1.28155157,
    -0.84162123,
    -0.52440051,
    -0.25334710,
    0.0,
    0.25334710,
    0.52440051,
    0.84162123,
    1.28155157,
)

# Reference training distribution parameters for the Azure PdM telemetry dataset.
DEFAULT_SENSOR_PROFILES: dict[str, dict[str, float]] = {
    "volt": {"mean": 170.78, "std": 15.51},
    "rotate": {"mean": 446.61, "std": 52.67},
    "pressure": {"mean": 100.86, "std": 11.04},
    "vibration": {"mean": 40.39, "std": 5.37},
}


@dataclass
class SensorReferenceProfile:
    """Reference distribution profile (mean, std, bin edges, and reference probabilities)."""

    sensor: str
    mean: float
    std: float
    interior_edges: list[float] = field(default_factory=list)
    reference_probs: list[float] = field(default_factory=list)

    @classmethod
    def from_mean_std(cls, sensor: str, mean: float, std: float) -> SensorReferenceProfile:
        safe_std = max(float(std), 1e-6)
        edges = [float(mean) + z * safe_std for z in Z_DECILES]
        n_bins = len(edges) + 1
        return cls(
            sensor=sensor,
            mean=float(mean),
            std=safe_std,
            interior_edges=edges,
            reference_probs=[1.0 / n_bins] * n_bins,
        )

    def bin_index(self, value: float) -> int:
        for idx, edge in enumerate(self.interior_edges):
            if value < edge:
                return idx
        return len(self.interior_edges)


def load_reference_profiles(profile_path: Path | None = None) -> dict[str, SensorReferenceProfile]:
    """Load sensor reference profiles from disk if present, otherwise use defaults."""
    if profile_path is not None and profile_path.is_file():
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        profiles: dict[str, SensorReferenceProfile] = {}
        for sensor in SENSORS:
            entry = payload.get(sensor, DEFAULT_SENSOR_PROFILES[sensor])
            if "interior_edges" in entry and "reference_probs" in entry:
                profiles[sensor] = SensorReferenceProfile(
                    sensor=sensor,
                    mean=float(entry["mean"]),
                    std=float(entry["std"]),
                    interior_edges=[float(x) for x in entry["interior_edges"]],
                    reference_probs=[float(x) for x in entry["reference_probs"]],
                )
            else:
                profiles[sensor] = SensorReferenceProfile.from_mean_std(
                    sensor=sensor,
                    mean=float(entry["mean"]),
                    std=float(entry["std"]),
                )
        return profiles

    return {
        sensor: SensorReferenceProfile.from_mean_std(
            sensor=sensor,
            mean=stats["mean"],
            std=stats["std"],
        )
        for sensor, stats in DEFAULT_SENSOR_PROFILES.items()
    }


class SensorDriftDetector:
    """Maintains a sliding window of incoming telemetry and computes PSI, KL, and JSD."""

    def __init__(
        self,
        window_size: int = 200,
        min_samples: int = 60,
        psi_warning: float = 0.15,
        psi_critical: float = 0.25,
        kl_warning: float = 0.08,
        kl_critical: float = 0.15,
        profile_path: Path | None = None,
    ) -> None:
        self.window_size = int(window_size)
        self.min_samples = int(min_samples)
        self.psi_warning = float(psi_warning)
        self.psi_critical = float(psi_critical)
        self.kl_warning = float(kl_warning)
        self.kl_critical = float(kl_critical)
        self.profiles = load_reference_profiles(profile_path)
        self.windows: dict[str, deque[float]] = {
            sensor: deque(maxlen=self.window_size) for sensor in SENSORS
        }

    def observe(self, features: Mapping[str, float]) -> None:
        """Record one incoming feature vector into the sliding sensor windows."""
        for sensor in SENSORS:
            if sensor in features:
                val = float(features[sensor])
                if math.isfinite(val):
                    self.windows[sensor].append(val)

    def observe_batch(self, batch: list[Mapping[str, float]]) -> None:
        """Record a batch of incoming feature vectors."""
        for features in batch:
            self.observe(features)

    def reset(self) -> None:
        """Clear all sliding sensor windows."""
        for window in self.windows.values():
            window.clear()

    def _classify_sensor(self, psi: float, kl: float) -> str:
        if psi >= self.psi_critical or kl >= self.kl_critical:
            return "CRITICAL"
        if psi >= self.psi_warning or kl >= self.kl_warning:
            return "WARNING"
        return "NORMAL"

    def evaluate(self) -> dict[str, object]:
        """Compute current drift metrics across all monitored sensors."""
        sensor_reports: dict[str, dict[str, object]] = {}
        max_psi = 0.0
        max_kl = 0.0
        max_jsd = 0.0
        drifted_sensors: list[str] = []
        worst_status = "NORMAL"
        min_window_len = min(len(w) for w in self.windows.values())
        ready = min_window_len >= self.min_samples

        for sensor in SENSORS:
            vals = list(self.windows[sensor])
            profile = self.profiles[sensor]
            n = len(vals)

            if n == 0:
                sensor_reports[sensor] = {
                    "sample_count": 0,
                    "ready": False,
                    "psi": 0.0,
                    "kl_divergence": 0.0,
                    "jsd_bits": 0.0,
                    "current_mean": None,
                    "current_std": None,
                    "reference_mean": profile.mean,
                    "reference_std": profile.std,
                    "mean_shift_sigma": 0.0,
                    "status": "COLLECTING",
                }
                continue

            cur_mean = sum(vals) / n
            cur_var = sum((v - cur_mean) ** 2 for v in vals) / max(n, 1)
            cur_std = cur_var**0.5
            shift_sigma = (cur_mean - profile.mean) / profile.std

            if n < self.min_samples:
                sensor_reports[sensor] = {
                    "sample_count": n,
                    "ready": False,
                    "psi": 0.0,
                    "kl_divergence": 0.0,
                    "jsd_bits": 0.0,
                    "current_mean": round(cur_mean, 4),
                    "current_std": round(cur_std, 4),
                    "reference_mean": profile.mean,
                    "reference_std": profile.std,
                    "mean_shift_sigma": round(shift_sigma, 4),
                    "status": "COLLECTING",
                }
                continue

            counts = [0] * len(profile.reference_probs)
            for v in vals:
                counts[profile.bin_index(v)] += 1

            psi = calculate_psi(profile.reference_probs, counts, pseudocount=1.0)
            kl, jsd = calculate_kl_and_jsd(profile.reference_probs, counts, pseudocount=1.0)
            status = self._classify_sensor(psi, kl)

            max_psi = max(max_psi, psi)
            max_kl = max(max_kl, kl)
            max_jsd = max(max_jsd, jsd)
            if status != "NORMAL":
                drifted_sensors.append(sensor)
            if status == "CRITICAL" or (status == "WARNING" and worst_status == "NORMAL"):
                worst_status = status

            sensor_reports[sensor] = {
                "sample_count": n,
                "ready": True,
                "psi": round(psi, 6),
                "kl_divergence": round(kl, 6),
                "jsd_bits": round(jsd, 6),
                "current_mean": round(cur_mean, 4),
                "current_std": round(cur_std, 4),
                "reference_mean": profile.mean,
                "reference_std": profile.std,
                "mean_shift_sigma": round(shift_sigma, 4),
                "status": status,
            }

        return {
            "ready": ready,
            "window_size": self.window_size,
            "min_samples": self.min_samples,
            "sample_count": min_window_len,
            "overall_status": worst_status if ready else "COLLECTING",
            "max_psi": round(max_psi, 6),
            "max_kl_divergence": round(max_kl, 6),
            "max_jsd_bits": round(max_jsd, 6),
            "drifted_sensors": drifted_sensors,
            "thresholds": {
                "psi_warning": self.psi_warning,
                "psi_critical": self.psi_critical,
                "kl_warning": self.kl_warning,
                "kl_critical": self.kl_critical,
            },
            "sensors": sensor_reports,
        }

    def generate_synthetic_window(
        self,
        scenario: str = "combined_shift",
        n_samples: int = 120,
        seed: int = 42,
        target_sensor: str = "vibration",
    ) -> list[dict[str, float]]:
        """Generate synthetic sensor observations matching Student 1 drift transformations."""
        if scenario not in {"normal", "mean_shift", "variance_shift", "combined_shift"}:
            raise ValueError(f"Unsupported drift scenario: {scenario}")
        if target_sensor not in self.profiles:
            raise ValueError(f"Unknown sensor: {target_sensor}")

        rng = random.Random(seed)
        samples: list[dict[str, float]] = []

        for _ in range(n_samples):
            row: dict[str, float] = {}
            for sensor in SENSORS:
                prof = self.profiles[sensor]
                val = rng.gauss(prof.mean, prof.std)
                if sensor == target_sensor:
                    if scenario == "mean_shift":
                        val = val + 0.5 * prof.std
                    elif scenario == "variance_shift":
                        val = prof.mean + 1.5 * (val - prof.mean)
                    elif scenario == "combined_shift":
                        val = prof.mean + 1.5 * ((val + 0.5 * prof.std) - prof.mean)
                row[sensor] = float(val)
            samples.append(row)

        return samples
