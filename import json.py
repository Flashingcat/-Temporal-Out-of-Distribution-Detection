import json
import math
import random,argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import gaussian_kde
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eegood.config import ExperimentConfig
from eegood.metrics import compute_auroc, generate_alarm_events, match_events, summarize_event_metrics
from eegood.models import WindowStandardizer, train_model
from eegood.pipeline import build_run_windows, collect_stage1_data, collect_stage2_data, model_predict
from eegood import load_subject_data


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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
    return np.concatenate([eigvecs[:, :n_filters], eigvecs[:, -n_filters:]], axis=1).astype(np.float32)


def csp_logvar_features(x: np.ndarray, filters: np.ndarray) -> np.ndarray:
    projected = np.einsum("cf,nft->nct", filters.T, x)
    power = np.sum(projected ** 2, axis=-1)
    power /= np.sum(power, axis=1, keepdims=True) + 1e-6
    return np.log10(np.clip(power, 1e-6, None)).astype(np.float32)


def evaluate_threshold(run_windows, stage1_pred_map, stage2_score_map, tau, config):
    run_results = []
    for run in run_windows:
        active_pred = stage1_pred_map[run.run_name]
        ood_score = stage2_score_map[run.run_name]
        hit_mask = active_pred & (ood_score > tau)
        pred_events = generate_alarm_events(run.window_ends, hit_mask, config.k_consecutive, config.window_size)
        tp, fp, fn, latencies, _ = match_events(pred_events, run.true_ood_events)
        ood_event_samples = sum(end - start for start, end in run.true_ood_events)
        run_results.append(
            {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "latencies": latencies,
                # "non_ood_samples": run.run_length - ood_event_samples,
            }
        )
    return summarize_event_metrics(run_results, config.fs)


def select_threshold(val_runs, stage1_pred_map, stage2_score_map, config):
    all_scores = []
    for run in val_runs:
        mask = (run.ood_labels >= 0) & (~run.transition_mask)
        all_scores.append(stage2_score_map[run.run_name][mask])
        # print('stage2_score_map[run.run_name][mask].shape',stage2_score_map[run.run_name][mask].shape)
    all_scores = np.concatenate(all_scores)
    #all_scores.shape (2201,)
    # print('all_scores.shape',all_scores.shape)
    quantiles = np.linspace(0.05, 0.99, 60)
    candidates = np.unique(np.quantile(all_scores, quantiles))

    best = None
    best_metrics = None
    best_id_fpr = math.inf
    constrained_found = False

    for tau in candidates:
        event_metrics = evaluate_threshold(val_runs, stage1_pred_map, stage2_score_map, tau, config)
        id_scores = []
        for run in val_runs:
            id_mask = (run.id_labels >= 0) & (~run.transition_mask)
            id_scores.append(stage2_score_map[run.run_name][id_mask])
        
        #id_scores.shape (1112,)
        #仅计算正常id样本
        id_scores = np.concatenate(id_scores)
        # print(id_scores.shape)

        # ID中的OOD检测误报率
        id_fpr = float(np.mean(id_scores > tau)) if id_scores.size > 0 else float("nan")
        satisfies = event_metrics["fa_per_min"] <= config.max_false_alarms_per_min
        if satisfies:
            constrained_found = True
        if constrained_found and not satisfies:
            continue
        key = (event_metrics["event_f1"], -id_fpr)
        if best is None or key > best:
            best = key
            best_metrics = {"tau": float(tau), "id_fpr": id_fpr, **event_metrics}
            best_id_fpr = id_fpr
        elif best is not None and abs(key[0] - best[0]) < 1e-9 and id_fpr < best_id_fpr:
            best = key
            best_metrics = {"tau": float(tau), "id_fpr": id_fpr, **event_metrics}
            best_id_fpr = id_fpr
    return best_metrics


def aggregate_window_metrics(run_windows, stage1_pred_map, stage2_pred_map, stage2_score_map, tau):
    task_true = []
    task_pred = []
    id_true = []
    id_pred = []
    ood_true = []
    ood_score = []
    id_score_for_fpr = []

    for run in run_windows:
        # stable = ~run.transition_mask
        #全放进来
        task_true.append(run.task_labels)
        task_pred.append(stage1_pred_map[run.run_name].astype(np.int16))

        #只把ID样本放进来
        id_mask = (run.id_labels >= 0)
        id_true.append(run.id_labels[id_mask])
        id_pred.append(stage2_pred_map[run.run_name][id_mask])
        id_score_for_fpr.append(stage2_score_map[run.run_name][id_mask])

        #只把任务态样本放进来
        ood_mask = (run.ood_labels >= 0)
        ood_true.append(run.ood_labels[ood_mask])
        ood_score.append(stage2_score_map[run.run_name][ood_mask])

    task_true = np.concatenate(task_true)
    task_pred = np.concatenate(task_pred)
    id_true = np.concatenate(id_true) if any(arr.size for arr in id_true) else np.array([])
    id_pred = np.concatenate(id_pred) if any(arr.size for arr in id_pred) else np.array([])
    ood_true = np.concatenate(ood_true)
    ood_score = np.concatenate(ood_score)
    id_score_for_fpr = np.concatenate(id_score_for_fpr) if any(arr.size for arr in id_score_for_fpr) else np.array([])

    return {
        "task_acc": float(np.mean(task_true == task_pred)),
        "id_cls_acc": float(np.mean(id_true == id_pred)) if id_true.size > 0 else float("nan"),
        "id_vs_ood_auroc": compute_auroc(ood_true, ood_score),
        "id_fpr": float(np.mean(id_score_for_fpr > tau)) if id_score_for_fpr.size > 0 else float("nan"),
        "ood_as_id_rate": float(np.mean(ood_score[ood_true == 1] <= tau)) if np.any(ood_true == 1) else float("nan"),
    }


def plot_ood_score_density(scores: np.ndarray, labels: np.ndarray, save_path: Path, title: str):
    valid_mask = np.isfinite(scores)
    scores = scores[valid_mask]
    labels = labels[valid_mask]
    if scores.size == 0:
        return

    x_min = 0.0
    x_max = 0.3
    x_grid = np.linspace(x_min, x_max, 400)

    fig, ax = plt.subplots(figsize=(8, 5))

    def plot_one(class_scores: np.ndarray, label_name: str, color: str):
        if class_scores.size == 0:
            return
        if class_scores.size < 2 or np.allclose(class_scores, class_scores[0]):
            ax.axvline(float(class_scores[0]), color=color, linewidth=2, label=label_name)
            return
        kde = gaussian_kde(class_scores)
        density = kde(x_grid)
        ax.plot(x_grid, density, color=color, linewidth=2, label=label_name)
        ax.fill_between(x_grid, density, color=color, alpha=0.25)

    plot_one(scores[labels == 1], "OOD (label=1)", "#d62728")
    plot_one(scores[labels == 0], "ID (label=0)", "#1f77b4")
    plot_one(scores[labels == -1], "Idle/Other (label=-1)", "#2ca02c")

    ax.set_xlabel("OOD score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_tau_vs_auroc(
    run_windows,
    stage1_pred_map,
    stage2_pred_map,
    stage2_score_map,
    save_path: Path,
    title: str,
):
    taus = np.round(np.arange(0.0, 1.0 + 0.001, 0.001), 3)
    aurocs = []
    best_tau = None
    best_auroc = -np.inf

    for tau in taus:
        metrics = aggregate_window_metrics(
            run_windows,
            stage1_pred_map,
            stage2_pred_map,
            stage2_score_map,
            float(tau),
        )
        auroc = float(metrics["id_fpr"])
        aurocs.append(auroc)
        if auroc > best_auroc:
            best_auroc = auroc
            best_tau = float(tau)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(taus, aurocs, color="#1f77b4", linewidth=2)
    ax.scatter([best_tau], [best_auroc], color="#d62728", s=40, zorder=3)
    ax.set_xlabel("Threshold (tau)")
    ax.set_ylabel("Window AUROC")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)

    return {
        "best_tau": best_tau,
        "best_auroc": best_auroc,
        "taus": taus,
        "aurocs": np.asarray(aurocs, dtype=np.float32),
    }


def plot_window_timeline(run, stage1_pred, stage2_score, tau: float, save_path: Path, title: str):
    x = run.window_starts
    if x.size == 0:
        return

    true_cls = np.full(x.shape[0], -1, dtype=np.int16)
    true_cls[run.task_labels == 0] = 0
    true_cls[run.id_labels >= 0] = 1
    true_cls[run.ood_labels == 1] = 2

    pred_cls = np.full(x.shape[0], -1, dtype=np.int16)
    active_mask = stage1_pred.astype(bool)
    pred_cls[~active_mask] = 0
    pred_cls[active_mask] = 1
    pred_cls[active_mask & (stage2_score > tau)] = 2

    color_map = {
        0: "#4c78a8",
        1: "#59a14f",
        2: "#e15759",
        -1: "#9d9da1",
    }
    label_map = {
        0: "Idle",
        1: "ID",
        2: "OOD",
        -1: "Other",
    }

    fig, ax = plt.subplots(figsize=(14, 2.6))
    y_true = np.full_like(x, 0.58, dtype=np.float32)
    y_pred = np.full_like(x, 0.42, dtype=np.float32)

    for cls in (0, 1, 2, -1):
        true_mask = true_cls == cls
        if np.any(true_mask):
            ax.scatter(
                x[true_mask],
                y_true[true_mask],
                s=18,
                c=color_map[cls],
                marker="s",
                label=f"True {label_map[cls]}",
            )

        pred_mask = pred_cls == cls
        if np.any(pred_mask):
            ax.scatter(
                x[pred_mask],
                y_pred[pred_mask],
                s=18,
                c=color_map[cls],
                marker="s",
                alpha=0.85,
                label=f"Pred {label_map[cls]}",
            )

    ax.set_yticks([0.42, 0.58])
    ax.set_yticklabels(["Pred", "True"])
    ax.set_ylim(0.34, 0.66)
    ax.set_xlabel("Window Start")
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.2)

    handles, labels = ax.get_legend_handles_labels()
    unique_handles = []
    unique_labels = []
    seen = set()
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    ax.legend(unique_handles, unique_labels, loc="upper right", ncol=4, fontsize=8)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def evaluate_subject(subject_id: int, base_model: str, config: ExperimentConfig, device: torch.device):
    subject_data = load_subject_data(config.dataset_root, subject_id, config)
    
    #train_runs[0].features.shape  (nums, 22, 250)
    train_runs = build_run_windows(subject_data["train"], "train", config)
    test_runs = build_run_windows(subject_data["test"], "test", config)

    #筛选掉了pure和artifacts
    #stage1_train['x'].shape (8944, 22, 250) 任务态＋静息态
    #stage2_train['x'].shape (3335, 22, 250) 仅包含左右手
    stage1_train = collect_stage1_data(train_runs)
    stage2_train = collect_stage2_data(train_runs)
    # print(stage1_train['x'].shape)
    # print(stage2_train['x'].shape)

    stage1_scaler = WindowStandardizer.fit(stage1_train["x"])
    stage2_scaler = WindowStandardizer.fit(stage2_train["x"])

    stage1_train_x = stage1_scaler.transform(stage1_train["x"])
    stage2_train_x = stage2_scaler.transform(stage2_train["x"])

    # stage1_train_x = (8944, 22, 250)
    stage1_model = train_model(
        base_model,
        stage1_train_x,
        stage1_train["y"],
        num_classes=2,
        chans=stage1_train_x.shape[1],
        samples=stage1_train_x.shape[2],
        batch_size=config.batch_size,
        epochs=config.stage1_epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
        seed=config.seed,
    ).model

    stage2_csp_filters = compute_csp_filters(stage2_train_x, stage2_train["y"], n_filters=3)
    stage2_train_feat = csp_logvar_features(stage2_train_x, stage2_csp_filters)
    stage2_feature_scaler = StandardScaler()
    stage2_train_feat = stage2_feature_scaler.fit_transform(stage2_train_feat)
    stage2_model = SVC(
        kernel="linear",
        C=1.0,
        class_weight="balanced",
        probability=True,
        random_state=config.seed,
    )
    stage2_model.fit(stage2_train_feat, stage2_train["y"])

    stage1_pred_map = {}
    for run in test_runs:
        x = stage1_scaler.transform(run.features)
        # logits.shape(nums, 2)
        logits, _ = model_predict(stage1_model, x, device, config.batch_size)
        # print(logits.shape)
        stage1_pred_map[run.run_name] = logits.argmax(axis=1).astype(bool)

    for run in test_runs:
        run.features = stage2_scaler.transform(run.features)

    results = []
    per_method_outputs = {}
    method_name = "CSP_SVM"
    stage2_pred_map = {}
    stage2_score_map = {}

    for run in test_runs:
        run_feat = csp_logvar_features(run.features, stage2_csp_filters)
        run_feat = stage2_feature_scaler.transform(run_feat)
        probs = stage2_model.predict_proba(run_feat)
        pred = stage2_model.predict(run_feat)
        scores = 1.0 - probs.max(axis=1)

        stage2_pred_map[run.run_name] = pred
        stage2_score_map[run.run_name] = scores
        labels = run.ood_labels

        mean_ood = scores[labels == 1].mean() if np.any(labels == 1) else float("nan")
        mean_id = scores[labels == 0].mean() if np.any(labels == 0) else float("nan")
        mean_idle = scores[labels == -1].mean() if np.any(labels == -1) else float("nan")

        plot_ood_score_density(
            scores=scores,
            labels=labels,
            save_path=Path(config.output_root) / "results" / "score_density" / f"{base_model}_A{subject_id:02d}_{method_name}_{run.run_name}.png",
            title=f"{base_model} | A{subject_id:02d} | {method_name} | {run.run_name}",
        )

    window_metrics = aggregate_window_metrics(
        test_runs,
        stage1_pred_map,
        stage2_pred_map,
        stage2_score_map,
        0.135,
    )
    for run in test_runs:
        plot_window_timeline(
            run=run,
            stage1_pred=stage1_pred_map[run.run_name],
            stage2_score=stage2_score_map[run.run_name],
            tau=0.135,
            save_path=Path(config.output_root) / "results" / "window_timeline" / f"{base_model}_A{subject_id:02d}_{method_name}_{run.run_name}.png",
            title=f"{base_model} | A{subject_id:02d} | {method_name} | {run.run_name} | tau=0.135",
        )
    # print(window_metrics)
    # tau_scan = plot_tau_vs_auroc(
    #     test_runs,
    #     stage1_pred_map,
    #     stage2_pred_map,
    #     stage2_score_map,
    #     save_path=Path(config.output_root) / "results" / "tau_auroc" / f"{base_model}_A{subject_id:02d}_{method_name}_tau_vs_auroc.png",
    #     title=f"{base_model} | A{subject_id:02d} | {method_name} | tau vs AUROC",
    # )

    event_metrics = evaluate_threshold(test_runs, stage1_pred_map, stage2_score_map, 0.135, config)
    results.append(
        {
            "subject": subject_id,
            "backbone": base_model,
            "method": method_name,
            **window_metrics,
            **event_metrics,
            "tau": 0.135,
        }
    )
    per_method_outputs[method_name] = {
        "threshold": 0.135,
        "window_metrics": window_metrics,
        "event_metrics": event_metrics,
    }
    print('results',results)
    print('per_method_outputs',per_method_outputs)
    exit(1)

    return results, per_method_outputs


def main():
    parser = argparse.ArgumentParser(description='ranking experiment')
    parser.add_argument('--gpu_id', type=int, default=0, help='gpu ID')
    args = parser.parse_args()

    config = ExperimentConfig()
    output_root = Path(config.output_root)
    results_root = output_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        device = torch.device("cuda:1")
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    all_results = []
    detailed = {}

    for base_model in ["eegnet", "shallowconvnet" ]:
        for subject_id in range(1, 10):
            print(f"Running backbone={base_model}, subject=A{subject_id:02d}", flush=True)
            subject_results, subject_detail = evaluate_subject(subject_id, base_model, config, device)
            all_results.extend(subject_results)
            detailed[f"{base_model}_A{subject_id:02d}"] = subject_detail

    result_df = pd.DataFrame(all_results)
    metric_columns = [
        "task_acc",
        "id_cls_acc",
        "id_vs_ood_auroc",
        "id_fpr",
        "event_precision",
        "event_recall",
        "event_f1",
        "mean_latency_sec",
        "fa_per_min",
        "tau",
    ]
    summary_df = result_df.groupby(["backbone", "method"], as_index=False)[metric_columns].mean()

    result_df.to_csv(results_root / "bnci2014001_subject_results.csv", index=False)
    summary_df.to_csv(results_root / "bnci2014001_summary.csv", index=False)
    (results_root / "bnci2014001_details.json").write_text(json.dumps(detailed, indent=2), encoding="utf-8")

    report_lines = [
        "# BNCI2014001 Initial Experiment",
        "",
        "Assumptions:",
        "- Session 1 uses runs 0-1 plus labeled runs 3-6 for training, run 2 plus labeled runs 7-8 for validation.",
        "- Session 2 is the test session.",
        "- Stable MI interval is defined as cue onset + 0.5 s to cue onset + 4.0 s.",
        f"- Window length = {config.window_seconds:.1f} s, stride = {config.step_size} samples (~{config.step_size / config.fs:.3f} s).",
        "- Physical GPU 1 was selected via CUDA_VISIBLE_DEVICES=1. Inside PyTorch it is exposed as cuda:0.",
        "",
        "## Macro Average",
        "",
        summary_df.to_string(index=False),
        "",
        "## Output Files",
        "",
        "- `results/bnci2014001_subject_results.csv`",
        "- `results/bnci2014001_summary.csv`",
        "- `results/bnci2014001_details.json`",
    ]
    (output_root / "README.md").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
