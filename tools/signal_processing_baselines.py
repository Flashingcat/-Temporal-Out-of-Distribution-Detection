from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score


DATASET_ROOT = Path("/mnt/data3/lch/OOD/EEG dataset/BNCI2014001")
RESULTS_ROOT = Path("/mnt/data3/lch/OOD/EEGOOD/results")
FS = 250
EEG_SLICE = slice(0, 22)
EOG_SLICE = slice(22, 25)
MOTOR_CHANNELS = [7, 9, 11, 13, 17]  # C3, Cz, C4 and nearby channels in the standard 22-ch order


def load_runs(file_path: Path):
    data = loadmat(str(file_path), squeeze_me=False, struct_as_record=False)["data"]
    runs = []
    for run_idx in range(data.shape[1]):
        obj = data[0, run_idx][0, 0]
        signal = np.asarray(obj.X, dtype=np.float32)
        trials = np.asarray(obj.trial).ravel().astype(int)
        labels = np.asarray(obj.y).ravel().astype(int)
        artifacts = np.asarray(obj.artifacts).ravel().astype(int)
        runs.append(
            {
                "run_idx": run_idx,
                "signal": signal,
                "trials": trials,
                "labels": labels,
                "artifacts": artifacts,
            }
        )
    return runs


def bandpower(segment: np.ndarray, fs: int, low: float, high: float) -> np.ndarray:
    x = segment.astype(np.float32)
    x = x - x.mean(axis=0, keepdims=True)
    taper = np.hanning(x.shape[0]).astype(np.float32)[:, None]
    fft = np.fft.rfft(x * taper, axis=0)
    power = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / fs)
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return np.zeros(x.shape[1], dtype=np.float32)
    return power[mask].mean(axis=0).astype(np.float32)


def robust_z(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad if mad > 1e-6 else np.std(values) + 1e-6
    return (values - median) / scale


def sweep_threshold(scores: np.ndarray, labels: np.ndarray, positive_high: bool = True):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    candidates = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 120)))

    best = None
    for tau in candidates:
        preds = (scores >= tau).astype(int) if positive_high else (scores <= tau).astype(int)
        metrics = {
            "threshold": float(tau),
            "accuracy": float(accuracy_score(labels, preds)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
            "precision": float(precision_score(labels, preds, zero_division=0)),
            "recall": float(recall_score(labels, preds, zero_division=0)),
        }
        key = (metrics["balanced_accuracy"], metrics["accuracy"], metrics["precision"])
        if best is None or key > best[0]:
            best = (key, metrics, preds)
    return best[1], best[2]


def collect_artifact_trials():
    rows = []
    for subject_id in range(1, 10):
        runs = load_runs(DATASET_ROOT / f"A{subject_id:02d}T.mat")
        for run in runs:
            if run["trials"].size == 0:
                continue
            signal = run["signal"]
            for trial_idx, (trial_start, artifact) in enumerate(zip(run["trials"], run["artifacts"]), start=1):
                start = int(trial_start) - 1
                end = min(signal.shape[0], start + int(round(4.0 * FS)))
                segment = signal[start:end]
                eeg = segment[:, EEG_SLICE]
                eog = segment[:, EOG_SLICE]
                eeg_ptp = np.mean(np.ptp(eeg, axis=0))
                eog_ptp = np.mean(np.ptp(eog, axis=0))
                eeg_hf_ratio = np.mean(bandpower(eeg, FS, 20, 45) / (bandpower(eeg, FS, 4, 20) + 1e-6))
                eog_lf_ratio = np.mean(bandpower(eog, FS, 0.5, 4) / (bandpower(eog, FS, 4, 20) + 1e-6))
                rows.append(
                    {
                        "subject": f"A{subject_id:02d}",
                        "run_idx": run["run_idx"],
                        "trial_idx": trial_idx,
                        "label": int(artifact),
                        "eeg_ptp": float(eeg_ptp),
                        "eog_ptp": float(eog_ptp),
                        "eeg_hf_ratio": float(eeg_hf_ratio),
                        "eog_lf_ratio": float(eog_lf_ratio),
                    }
                )

    df = pd.DataFrame(rows)
    df["score"] = (
        0.30 * robust_z(df["eeg_ptp"].to_numpy())
        + 0.35 * robust_z(df["eog_ptp"].to_numpy())
        + 0.20 * robust_z(df["eeg_hf_ratio"].to_numpy())
        + 0.15 * robust_z(df["eog_lf_ratio"].to_numpy())
    )
    return df


def build_task_labels(signal_len: int, trials: np.ndarray) -> np.ndarray:
    labels = np.zeros(signal_len, dtype=np.int8)
    for trial_start in trials:
        start = int(trial_start) - 1 + int(round(0.5 * FS))
        end = min(signal_len, int(trial_start) - 1 + int(round(4.0 * FS)))
        if start < end:
            labels[start:end] = 1
    return labels


def collect_rest_task_windows(window_seconds: float = 1.0, step_seconds: float = 0.5):
    win = int(round(window_seconds * FS))
    step = int(round(step_seconds * FS))
    rows = []

    idle_baselines = {}
    for subject_id in range(1, 10):
        runs = load_runs(DATASET_ROOT / f"A{subject_id:02d}T.mat")
        idle_segments = [run["signal"][:, EEG_SLICE][:, MOTOR_CHANNELS] for run in runs if run["trials"].size == 0]
        idle_concat = np.concatenate(idle_segments, axis=0)
        baseline = np.log(np.mean(bandpower(idle_concat, FS, 8, 30)) + 1e-6)
        idle_baselines[f"A{subject_id:02d}"] = float(baseline)

        for run in runs:
            eeg = run["signal"][:, EEG_SLICE]
            sample_labels = build_task_labels(eeg.shape[0], run["trials"])
            for start in range(0, eeg.shape[0] - win + 1, step):
                end = start + win
                label_ratio = sample_labels[start:end].mean()
                if label_ratio >= 0.9:
                    label = 1
                elif label_ratio <= 0.1:
                    label = 0
                else:
                    continue
                segment = eeg[start:end][:, MOTOR_CHANNELS]
                mu_beta = np.log(np.mean(bandpower(segment, FS, 8, 30)) + 1e-6)
                low_freq = np.log(np.mean(bandpower(segment, FS, 1, 4)) + 1e-6)
                asym = abs(
                    np.log(np.mean(bandpower(segment[:, [0]], FS, 8, 30)) + 1e-6)
                    - np.log(np.mean(bandpower(segment[:, [2]], FS, 8, 30)) + 1e-6)
                )
                score = (idle_baselines[f"A{subject_id:02d}"] - mu_beta) + 0.2 * asym - 0.1 * low_freq
                rows.append(
                    {
                        "subject": f"A{subject_id:02d}",
                        "run_idx": run["run_idx"],
                        "start": start,
                        "label": label,
                        "score": float(score),
                    }
                )

    return pd.DataFrame(rows)


def collect_eog_vs_mi_runs():
    rows = []
    for subject_id in range(1, 10):
        runs = load_runs(DATASET_ROOT / f"A{subject_id:02d}T.mat")
        for run in runs:
            signal = run["signal"]
            eeg = signal[:, EEG_SLICE][:, MOTOR_CHANNELS]
            eog = signal[:, EOG_SLICE]
            eog_lf = np.mean(bandpower(eog, FS, 0.5, 4))
            eog_mid = np.mean(bandpower(eog, FS, 4, 20))
            eeg_mu_beta = np.mean(bandpower(eeg, FS, 8, 30))
            eog_ptp = np.mean(np.ptp(eog, axis=0))
            score = np.log(eog_lf + 1e-6) - np.log(eeg_mu_beta + 1e-6) + 0.15 * np.log(eog_ptp + 1e-6) - 0.1 * np.log(eog_mid + 1e-6)
            rows.append(
                {
                    "subject": f"A{subject_id:02d}",
                    "run_idx": run["run_idx"],
                    "label": 1 if run["trials"].size == 0 else 0,  # 1 = EOG calibration run, 0 = MI run
                    "score": float(score),
                }
            )
    return pd.DataFrame(rows)


def main():
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    artifact_df = collect_artifact_trials()
    artifact_metrics, artifact_preds = sweep_threshold(artifact_df["score"], artifact_df["label"], positive_high=True)
    artifact_df["pred"] = artifact_preds
    artifact_df.to_csv(RESULTS_ROOT / "signal_artifact_trials.csv", index=False)

    rest_task_df = collect_rest_task_windows()
    rest_task_metrics, rest_task_preds = sweep_threshold(rest_task_df["score"], rest_task_df["label"], positive_high=True)
    rest_task_df["pred"] = rest_task_preds
    rest_task_df.to_csv(RESULTS_ROOT / "signal_rest_task_windows.csv", index=False)

    eog_mi_df = collect_eog_vs_mi_runs()
    eog_mi_metrics, eog_mi_preds = sweep_threshold(eog_mi_df["score"], eog_mi_df["label"], positive_high=True)
    eog_mi_df["pred"] = eog_mi_preds
    eog_mi_df.to_csv(RESULTS_ROOT / "signal_eog_vs_mi_runs.csv", index=False)

    summary = pd.DataFrame(
        [
            {"task": "artifact_trial_detection", **artifact_metrics},
            {"task": "rest_vs_task_window_detection", **rest_task_metrics},
            {"task": "eog_calibration_vs_mi_run", **eog_mi_metrics},
        ]
    )
    summary.to_csv(RESULTS_ROOT / "signal_processing_summary.csv", index=False)

    report_lines = [
        "# Signal Processing Baselines on BNCI2014001 T Session",
        "",
        "These baselines use only handcrafted signal-processing scores and a single threshold per task.",
        "Thresholds are selected by sweeping the evaluated dataset itself, so the numbers are optimistic quick-look results.",
        "",
        summary.to_string(index=False),
    ]
    (RESULTS_ROOT / "signal_processing_summary.md").write_text("\n".join(report_lines), encoding="utf-8")

    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
