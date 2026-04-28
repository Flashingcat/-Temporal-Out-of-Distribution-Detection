import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from eegood import load_subject_data
from eegood.config import ExperimentConfig
from eegood.models import WindowStandardizer, train_model
from eegood.pipeline import build_run_windows, collect_stage1_data


MOTOR_CHANNELS = [7, 9, 11, 13, 17]
FBANDS = ((4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 30))
FAST_BANDS = ((4, 8), (8, 13), (13, 30), (30, 40))


def set_seed(seed: int, device: torch.device):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def bandpower_batch(x: np.ndarray, fs: int, low: float, high: float) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    x = x - x.mean(axis=-1, keepdims=True)
    taper = np.hanning(x.shape[-1]).astype(np.float32)
    fft = np.fft.rfft(x * taper[None, None, :], axis=-1)
    power = np.abs(fft) ** 2
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    mask = (freqs >= low) & (freqs < high)
    if not np.any(mask):
        return np.zeros(x.shape[:2], dtype=np.float32)
    return power[..., mask].mean(axis=-1).astype(np.float32)


def extract_fast_bandpower_features(x: np.ndarray, fs: int) -> np.ndarray:
    x_motor = x[:, MOTOR_CHANNELS, :]
    features = []
    for low, high in FAST_BANDS:
        bp = bandpower_batch(x_motor, fs, low, high)
        features.append(np.log1p(bp))
        features.append(np.log1p(bp.mean(axis=1, keepdims=True)))

    mu = bandpower_batch(x_motor, fs, 8, 13)
    beta = bandpower_batch(x_motor, fs, 13, 30)
    theta = bandpower_batch(x_motor, fs, 4, 8)
    gamma = bandpower_batch(x_motor, fs, 30, 40)
    total = mu + beta + theta + gamma + 1e-6
    ratios = np.stack(
        [
            mu.mean(axis=1),
            beta.mean(axis=1),
            theta.mean(axis=1),
            gamma.mean(axis=1),
            (mu / total).mean(axis=1),
            (beta / total).mean(axis=1),
            np.log1p(mu.mean(axis=1)) - np.log1p(beta.mean(axis=1)),
        ],
        axis=1,
    )
    asym = np.stack(
        [
            np.log1p(mu[:, 0]) - np.log1p(mu[:, 2]),
            np.log1p(beta[:, 0]) - np.log1p(beta[:, 2]),
        ],
        axis=1,
    )
    variance = np.log1p(np.var(x_motor, axis=-1))
    line_length = np.log1p(np.abs(np.diff(x_motor, axis=-1)).mean(axis=-1))
    out = np.concatenate(features + [ratios, asym, variance, line_length], axis=1)
    return out.astype(np.float32)


def extract_hybrid_fast_csp_features(
    train_x: np.ndarray,
    train_y: np.ndarray,
    data_x: np.ndarray,
    fs: int,
) -> Tuple[np.ndarray, Dict[str, object]]:
    csp_filters = compute_csp_filters(train_x, train_y, n_filters=3)
    csp_feat = csp_logvar_features(data_x, csp_filters)
    fast_feat = extract_fast_bandpower_features(data_x, fs)
    return np.concatenate([fast_feat, csp_feat], axis=1).astype(np.float32), {"csp_filters": csp_filters}


def apply_hybrid_fast_csp_features(data_x: np.ndarray, fs: int, metadata: Dict[str, object]) -> np.ndarray:
    csp_feat = csp_logvar_features(data_x, metadata["csp_filters"])
    fast_feat = extract_fast_bandpower_features(data_x, fs)
    return np.concatenate([fast_feat, csp_feat], axis=1).astype(np.float32)


def compute_csp_filters(x: np.ndarray, y: np.ndarray, n_filters: int = 3) -> np.ndarray:
    classes = np.unique(y)
    if classes.size != 2:
        raise ValueError(f"CSP expects 2 classes, got {classes}")
    x0 = x[y == classes[0]]
    x1 = x[y == classes[1]]
    sigma0 = np.zeros((x.shape[1], x.shape[1]), dtype=np.float64)
    sigma1 = np.zeros_like(sigma0)
    for sample in x0:
        sigma0 += np.cov(sample)
    for sample in x1:
        sigma1 += np.cov(sample)
    sigma0 /= max(1, x0.shape[0])
    sigma1 /= max(1, x1.shape[0])
    sigma0 += 1e-8 * np.eye(sigma0.shape[0])
    sigma1 += 1e-8 * np.eye(sigma1.shape[0])
    eigvecs, eigvals, _ = np.linalg.svd(np.linalg.pinv(sigma1) @ sigma0)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    w0 = eigvecs[:, :n_filters]
    w1 = eigvecs[:, -n_filters:]
    return np.concatenate([w0, w1], axis=1).astype(np.float32)


def csp_logvar_features(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    projected = np.einsum("cf,nft->nct", filters.T, x)
    power = np.sum(projected ** 2, axis=-1)
    power /= np.sum(power, axis=1, keepdims=True) + 1e-6
    return np.log10(np.clip(power, 1e-6, None)).astype(np.float32)


def extract_fbcsp_features(
    train_x: np.ndarray,
    train_y: np.ndarray,
    data_x: np.ndarray,
    fs: int,
    n_filters: int = 2,
) -> Tuple[np.ndarray, List[Tuple[Tuple[float, float], np.ndarray]]]:
    features = []
    specs = []
    for low, high in FBANDS:
        train_band = bandpass_fft(train_x, fs, low, high)
        filters = compute_csp_filters(train_band, train_y, n_filters=n_filters)
        band = bandpass_fft(data_x, fs, low, high)
        features.append(csp_logvar_features(band, filters))
        specs.append(((low, high), filters))
    return np.concatenate(features, axis=1).astype(np.float32), specs


def apply_fbcsp_features(
    data_x: np.ndarray,
    fs: int,
    specs: List[Tuple[Tuple[float, float], np.ndarray]],
) -> np.ndarray:
    features = []
    for (low, high), filters in specs:
        band = bandpass_fft(data_x, fs, low, high)
        features.append(csp_logvar_features(band, filters))
    return np.concatenate(features, axis=1).astype(np.float32)


def bandpass_fft(x: np.ndarray, fs: int, low: float, high: float) -> np.ndarray:
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    spec = np.fft.rfft(x.astype(np.float32), axis=-1)
    mask = (freqs >= low) & (freqs < high)
    spec[..., ~mask] = 0
    return np.fft.irfft(spec, n=x.shape[-1], axis=-1).astype(np.float32)


@dataclass
class ClassicalModelBundle:
    name: str
    estimator: object
    train_transform: object
    test_transform: object


class FastSubjectAdaptiveClassifier:
    def __init__(self):
        self.scaler = StandardScaler()
        self.clf = LinearDiscriminantAnalysis()

    def fit(self, x: np.ndarray, y: np.ndarray):
        feats = extract_fast_bandpower_features(x, fs=250)
        feats = self.scaler.fit_transform(feats)
        self.clf.fit(feats, y)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        feats = extract_fast_bandpower_features(x, fs=250)
        feats = self.scaler.transform(feats)
        return self.clf.predict(feats)


def build_classical_models(
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    fs: int,
    seed: int,
) -> List[ClassicalModelBundle]:
    del seed
    bundles: List[ClassicalModelBundle] = []

    fast_train = extract_fast_bandpower_features(train_x, fs)
    fast_val = extract_fast_bandpower_features(val_x, fs)

    csp_filters = compute_csp_filters(train_x, train_y, n_filters=3)
    csp_train = csp_logvar_features(train_x, csp_filters)
    csp_val = csp_logvar_features(val_x, csp_filters)

    fbcsp_train, fbcsp_specs = extract_fbcsp_features(train_x, train_y, train_x, fs, n_filters=2)
    fbcsp_val = apply_fbcsp_features(val_x, fs, fbcsp_specs)

    hybrid_train, hybrid_meta = extract_hybrid_fast_csp_features(train_x, train_y, train_x, fs)
    hybrid_val = apply_hybrid_fast_csp_features(val_x, fs, hybrid_meta)

    candidates = [
        (
            "fast_bandpower_lda",
            Pipeline([("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis())]),
            fast_train,
            fast_val,
        ),
        (
            "fast_bandpower_logreg",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=2000, solver="liblinear", class_weight="balanced")),
                ]
            ),
            fast_train,
            fast_val,
        ),
        (
            "fast_bandpower_svm",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", LinearSVC(C=0.5, class_weight="balanced", dual=False, max_iter=10000)),
                ]
            ),
            fast_train,
            fast_val,
        ),
        (
            "swpc_csp_lda",
            Pipeline([("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis())]),
            csp_train,
            csp_val,
        ),
        (
            "fbcsp_mibif_lda",
            Pipeline(
                [
                    ("selector", SelectKBest(score_func=mutual_info_classif, k=min(12, fbcsp_train.shape[1]))),
                    ("scaler", StandardScaler()),
                    ("clf", LinearDiscriminantAnalysis()),
                ]
            ),
            fbcsp_train,
            fbcsp_val,
        ),
        (
            "hybrid_fast_csp_logreg",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("selector", SelectKBest(score_func=mutual_info_classif, k=min(20, hybrid_train.shape[1]))),
                    ("clf", LogisticRegression(max_iter=2000, solver="liblinear", class_weight="balanced")),
                ]
            ),
            hybrid_train,
            hybrid_val,
        ),
    ]

    for name, estimator, train_feat, val_feat in candidates:
        estimator.fit(train_feat, train_y)
        val_pred = estimator.predict(val_feat)
        score = balanced_accuracy_score(val_y, val_pred)
        bundles.append(
            ClassicalModelBundle(
                name=f"{name}__val_bacc_{score:.4f}",
                estimator=estimator,
                train_transform=(fast_train, csp_train, fbcsp_train, hybrid_train, csp_filters, fbcsp_specs, hybrid_meta),
                test_transform=(name, csp_filters, fbcsp_specs, hybrid_meta),
            )
        )
    return bundles


def prepare_features_for_bundle(bundle: ClassicalModelBundle, x: np.ndarray, fs: int) -> np.ndarray:
    method_name, csp_filters, fbcsp_specs, hybrid_meta = bundle.test_transform
    if method_name.startswith("fast_bandpower"):
        return extract_fast_bandpower_features(x, fs)
    if method_name == "swpc_csp_lda":
        return csp_logvar_features(x, csp_filters)
    if method_name == "fbcsp_mibif_lda":
        return apply_fbcsp_features(x, fs, fbcsp_specs)
    if method_name == "hybrid_fast_csp_logreg":
        return apply_hybrid_fast_csp_features(x, fs, hybrid_meta)
    raise ValueError(f"Unsupported classical method {method_name}")


def benchmark_classical_method(
    bundle: ClassicalModelBundle,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    fs: int,
) -> Dict[str, float]:
    del train_x, train_y, val_x, val_y
    method_name = bundle.name.split("__val_bacc_")[0]
    test_feat = prepare_features_for_bundle(bundle, test_x, fs)
    test_pred = bundle.estimator.predict(test_feat)
    metrics = compute_metrics(test_y, test_pred)
    speed = measure_classical_speed(bundle, test_x[: min(256, len(test_x))], fs)
    return {
        "method": method_name,
        **metrics,
        **speed,
    }


def measure_classical_speed(bundle: ClassicalModelBundle, x: np.ndarray, fs: int, repeat: int = 3) -> Dict[str, float]:
    method_name = bundle.name.split("__val_bacc_")[0]
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for idx in range(x.shape[0]):
            feat = prepare_features_for_bundle(bundle, x[idx: idx + 1], fs)
            _ = bundle.estimator.predict(feat)
        elapsed = time.perf_counter() - start
        times.append(elapsed / x.shape[0])
        # print(x.shape[0])
    return {
        "decode_time_sec_per_window": float(np.mean(times)),
        "decode_windows_per_sec": float(1.0 / max(np.mean(times), 1e-9)),
        "speed_measurement_windows": int(x.shape[0]),
        "speed_measurement_repeats": repeat,
        "method_internal_name": method_name,
    }


def benchmark_torch_model(
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    val_x: np.ndarray,
    val_y: np.ndarray,
    test_x: np.ndarray,
    test_y: np.ndarray,
    device: torch.device,
    config: ExperimentConfig,
    seed: int,
) -> Dict[str, float]:
    scaler = WindowStandardizer.fit(train_x)
    train_x_s = scaler.transform(train_x)
    val_x_s = scaler.transform(val_x)
    test_x_s = scaler.transform(test_x)

    model = train_model(
        model_name=model_name,
        train_x=train_x_s,
        train_y=train_y,
        val_x=val_x_s,
        val_y=val_y,
        num_classes=2,
        chans=train_x.shape[1],
        samples=train_x.shape[2],
        batch_size=config.batch_size,
        epochs=config.stage1_epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
        seed=config.seed,
    ).model
    pred = torch_predict(model, test_x_s, device, config.batch_size)
    metrics = compute_metrics(test_y, pred)
    speed = measure_torch_speed(model, test_x_s[: min(256, len(test_x_s))], device)
    return {
        "method": model_name,
        **metrics,
        **speed,
    }


@torch.no_grad()
def torch_predict(model, x: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    outputs = []
    tensor = torch.from_numpy(x.astype(np.float32))
    for start in range(0, len(tensor), batch_size):
        batch = tensor[start: start + batch_size].to(device)
        logits = model(batch)
        outputs.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0).astype(np.int64)


@torch.no_grad()
def measure_torch_speed(model, x: np.ndarray, device: torch.device, repeat: int = 3) -> Dict[str, float]:
    model.eval()
    tensor = torch.from_numpy(x.astype(np.float32))
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        for idx in range(tensor.shape[0]):
            batch = tensor[idx: idx + 1].to(device)
            _ = model(batch)
        elapsed = time.perf_counter() - start
        times.append(elapsed / tensor.shape[0])
    mean_time = float(np.mean(times))
    return {
        "decode_time_sec_per_window": mean_time,
        "decode_windows_per_sec": float(1.0 / max(mean_time, 1e-9)),
        "speed_measurement_windows": int(tensor.shape[0]),
        "speed_measurement_repeats": repeat,
    }


def gather_stage1_splits(config: ExperimentConfig, subject_id: int):
    subject_data = load_subject_data(config.dataset_root, subject_id, config)
    train_runs = build_run_windows(subject_data["train"], "train", config)
    val_runs = build_run_windows(subject_data["val"], "val", config)
    test_runs = build_run_windows(subject_data["test"], "test", config)
    stage1_train = collect_stage1_data(train_runs)
    stage1_val = collect_stage1_data(val_runs)
    stage1_test = collect_stage1_data(test_runs)
    return stage1_train, stage1_val, stage1_test


def evaluate_subject(subject_id: int, config: ExperimentConfig, device: torch.device, selected_methods=None) -> List[Dict[str, float]]:
    stage1_train, stage1_val, stage1_test = gather_stage1_splits(config, subject_id)
    train_x = stage1_train["x"].astype(np.float32)
    train_y = stage1_train["y"].astype(np.int64)
    # print(train_x.shape,train_y.shape)
    val_x = stage1_val["x"].astype(np.float32)
    val_y = stage1_val["y"].astype(np.int64)
    test_x = stage1_test["x"].astype(np.float32)
    test_y = stage1_test["y"].astype(np.int64)

    results = []
    classical_models = build_classical_models(train_x, train_y, val_x, val_y, config.fs, config.seed + subject_id)
    for bundle in classical_models:
        out = benchmark_classical_method(bundle, train_x, train_y, val_x, val_y, test_x, test_y, config.fs)
        if selected_methods is not None and out["method"] not in selected_methods:
            continue
        out["subject"] = subject_id
        results.append(out)

    for model_name in ("eegnet", "shallowconvnet"):
        if selected_methods is not None and model_name not in selected_methods:
            continue
        out = benchmark_torch_model(
            model_name=model_name,
            train_x=train_x,
            train_y=train_y,
            val_x=val_x,
            val_y=val_y,
            test_x=test_x,
            test_y=test_y,
            device=device,
            config=config,
            seed=config.seed,
        )
        out["subject"] = subject_id
        results.append(out)
    return results


def summarize_results(result_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "decode_time_sec_per_window",
        "decode_windows_per_sec",
    ]
    return result_df.groupby("method", as_index=False)[metric_cols].mean().sort_values(
        ["balanced_accuracy", "decode_time_sec_per_window"], ascending=[False, True]
    )


def save_outputs(output_dir: Path, result_df: pd.DataFrame, args):
    summary_df = summarize_results(result_df)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_dir / "subject_results.csv", index=False)
    summary_df.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "summary.md").write_text(
        "# Rest vs Task Benchmark\n\n" + summary_df.to_string(index=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "subjects": args.subjects,
                "device": args.device,
                "stage1_epochs": args.stage1_epochs,
                "batch_size": args.batch_size,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Benchmark rest-vs-task decoding methods on BNCI2014001.")
    parser.add_argument("--subjects", nargs="*", type=int, default=list(range(1, 10)))
    parser.add_argument("--output-dir", type=str, default="/mnt/data3/lch/OOD/EEGOOD/results/rest_task_benchmark")
    parser.add_argument("--device", type=str, default="cuda:2")
    parser.add_argument("--stage1-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--methods", nargs="*", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(1)
    set_seed(42, device)
    config = ExperimentConfig(stage1_epochs=args.stage1_epochs, batch_size=args.batch_size)
 
    output_dir = Path(args.output_dir)
    all_results = []
    completed_subjects = set()
    subject_result_path = output_dir / "subject_results.csv"
    selected_methods = set(args.methods) if args.methods else None
    if args.resume and subject_result_path.exists():
        existing = pd.read_csv(subject_result_path)
        existing = existing.dropna(how="all").copy()
        if "subject" in existing.columns:
            existing = existing[existing["subject"].notna()].copy()
        if not existing.empty:
            all_results.extend(existing.to_dict("records"))
            if selected_methods is None:
                completed_subjects = set(int(s) for s in existing["subject"].dropna().unique())
            else:
                for subject_id, subject_df in existing.groupby("subject"):
                    if pd.isna(subject_id):
                        continue
                    done_methods = set(subject_df["method"].tolist())
                    if selected_methods.issubset(done_methods):
                        completed_subjects.add(int(subject_id))

    for subject_id in args.subjects:
        if subject_id in completed_subjects:
            print(f"[rest-task] subject={subject_id} skip (already completed)", flush=True)
            continue
        print(f"[rest-task] subject={subject_id} start", flush=True)
        subject_results = evaluate_subject(subject_id, config, device, selected_methods=selected_methods)
        all_results.extend(subject_results)
        save_outputs(output_dir, pd.DataFrame(all_results), args)
        print(f"[rest-task] subject={subject_id} done", flush=True)

    result_df = pd.DataFrame(all_results)
    summary_df = save_outputs(output_dir, result_df, args)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
