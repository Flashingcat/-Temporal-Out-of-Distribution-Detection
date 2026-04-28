import json
import copy
import math
import random,argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import gaussian_kde
from sklearn.svm import SVC

from eegood.config import ExperimentConfig
from eegood.metrics import compute_auroc, compute_fpr95, generate_alarm_events, match_events, summarize_event_metrics
from eegood.models import WindowStandardizer, build_model, train_model
from eegood.pipeline import build_run_windows, collect_stage1_data, collect_stage2_data, model_predict
from eegood.runtime import configure_runtime
from eegood import load_subject_data
from method import (
    MSPMethod,
    ODINMethod,
    OpenMaxMethod,
    GOpenMaxMethod,
    EBOMethod,
    MaxLogitMethod,
    GradNormMethod,
    DICEMethod,
    ReActMethod,
    VIMMethod,
    GRAMMethod,
    TemporalDensityMethod,
    TemporaMethod,
    TemporaEBOMethod,
    TimePlusMethod,
    TemporalGRAMMethod,
)

TEMPORAL_METRICS = [
    "second_order_l2",
    # "euclidean",
    # "manhattan",
    # "cosine",
    # "correlation",
    # "canberra",
    # "braycurtis",
]
OVERLAP_BIN_STEP_SECONDS = 0.125


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _merge_overlap_stats(target, source):
    for bucket, payload in source.items():
        if bucket not in target:
            target[bucket] = {"hits": 0, "total": 0}
        target[bucket]["hits"] += int(payload["hits"])
        target[bucket]["total"] += int(payload["total"])


def _compute_stage1_overlap_task_accuracy(test_records, stage1_model, stage1_scaler, config, device):
    stats = {}
    win = int(config.window_size)
    step = int(config.step_size)
    fs = float(config.fs)
    max_task_sec = float(config.window_seconds)

    for run in test_records:
        starts = np.arange(0, run.signal.shape[0] - win + 1, step, dtype=np.int32)
        ends = starts + win
        feat_list = []
        bucket_list = []

        for s, e in zip(starts, ends):
            segment = run.sample_labels[s:e]
            if np.any(segment < 0):
                continue

            # Keep only rest->task transition windows:
            # prefix must be all rest (0), suffix must be all task (!=0).
            if segment[0] != 0 or segment[-1] == 0:
                continue
            is_rest = segment == 0
            transition_idx = np.flatnonzero(~is_rest)
            if transition_idx.size == 0:
                continue
            t0 = int(transition_idx[0])
            if t0 <= 0:
                continue
            if not np.all(is_rest[:t0]):
                continue
            if np.any(segment[t0:] == 0):
                continue

            task_samples = int(np.count_nonzero(segment != 0))
            if task_samples <= 0:
                continue

            task_sec = task_samples / fs
            bucket = float(np.round(task_sec / OVERLAP_BIN_STEP_SECONDS) * OVERLAP_BIN_STEP_SECONDS)
            bucket = min(max(bucket, OVERLAP_BIN_STEP_SECONDS), max_task_sec)

            feat_list.append(run.signal[s:e].T.astype(np.float32, copy=False))
            bucket_list.append(bucket)

        if not feat_list:
            continue

        x = stage1_scaler.transform(np.stack(feat_list, axis=0))
        logits, _ = model_predict(stage1_model, x, device, config.batch_size)
        pred_task = logits.argmax(axis=1).astype(np.int16)

        for bucket, pred in zip(bucket_list, pred_task):
            if bucket not in stats:
                stats[bucket] = {"hits": 0, "total": 0}
            stats[bucket]["total"] += 1
            if int(pred) == 1:
                stats[bucket]["hits"] += 1

    return stats


def _checkpoint_path(config: ExperimentConfig, dataset_tag: str, subject_id: int, stage: str, model_name: str, epochs: int) -> Path:
    ckpt_dir = Path(config.output_root) / "results" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f"{dataset_tag}_sub{subject_id:02d}_{stage}_{model_name}_seed{config.seed}_ep{epochs}.pt"


def load_or_train_cached_model(
    config: ExperimentConfig,
    dataset_tag: str,
    subject_id: int,
    stage: str,
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    num_classes: int,
    chans: int,
    samples: int,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device,
):
    ckpt_path = _checkpoint_path(config, dataset_tag, subject_id, stage, model_name, epochs)
    if ckpt_path.exists():
        model = build_model(
            model_name=model_name,
            num_classes=num_classes,
            chans=chans,
            samples=samples,
            device=device,
        )
        payload = torch.load(ckpt_path, map_location=device)
        state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
        model.load_state_dict(state_dict)
        model.eval()
        print(f"Loaded checkpoint: {ckpt_path}", flush=True)
        return model

    model = train_model(
        model_name=model_name,
        train_x=train_x,
        train_y=train_y,
        num_classes=num_classes,
        chans=chans,
        samples=samples,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
        seed=config.seed,
    ).model
    torch.save({"state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved checkpoint: {ckpt_path}", flush=True)
    return model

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

    id_scores = []
    for run in val_runs:
        id_mask = (run.id_labels >= 0) & (~run.transition_mask)
        id_scores.append(stage2_score_map[run.run_name][id_mask])
    id_scores = np.concatenate(id_scores)

    for tau in candidates:
        event_metrics = evaluate_threshold(val_runs, stage1_pred_map, stage2_score_map, tau, config)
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
        "fpr95": compute_fpr95(ood_true, ood_score),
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


def fit_ood_method(method, stage2_model, stage2_train_x, stage2_train_y, train_logits, train_feats, device, batch_size):
    fit_method = getattr(method, "base_method", method)
    fit_train_x = stage2_train_x
    fit_train_logits = train_logits
    fit_train_feats = train_feats

    if fit_method.name in {"OpenMax", "G-OpenMax"}:
        fit_method.fit(fit_train_logits, fit_train_feats, stage2_train_y)
    elif fit_method.name in {"DICE", "ReAct", "VIM"}:
        fit_method.fit(stage2_model, fit_train_x, device, batch_size)
    elif fit_method.name == "GRAM":
        fit_method.fit(stage2_model, fit_train_x, stage2_train_y, device, batch_size)
    else:
        base_name = str(fit_method.name).split("@", 1)[0]
        if base_name in {"TempDens", "TempGRAM", "Temp", "TempEBO"}:
            fit_method.fit(stage2_model, fit_train_x, stage2_train_y, device, batch_size)
    return method


def build_tempgram_ablation_scores(extra):
    id_cls = np.asarray(extra["id_cls"], dtype=np.float32)
    id_gram = np.asarray(extra["id_gram"], dtype=np.float32)
    id_temp = np.asarray(extra["id_temp"], dtype=np.float32)

    return {
        "TempGRAM-ablate:-id_cls": -id_cls,
        "TempGRAM-ablate:-id_gram": -id_gram,
        "TempGRAM-ablate:-id_temp": -id_temp,
        "TempGRAM-ablate:-id_cls-id_gram": -id_cls - id_gram,
        "TempGRAM-ablate:-id_cls-id_temp": -id_cls - id_temp,
        "TempGRAM-ablate:-id_gram-id_temp": -id_gram - id_temp,
    }


def evaluate_subject(
    subject_id: int,
    base_model: str,
    config: ExperimentConfig,
    device: torch.device,
    plot_timeline: bool = False,
):
    subject_data = load_subject_data(config.dataset_root, subject_id, config)
    
    #train_runs[0].features.shape  (nums, 22, 250)
    train_runs = build_run_windows(subject_data["train"], "train", config,'bnci')
    test_runs = build_run_windows(subject_data["test"], "test", config,'bnci')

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
    stage1_model = load_or_train_cached_model(
        config=config,
        dataset_tag="bnci2014001",
        subject_id=subject_id,
        stage="stage1",
        model_name="eegnet",
        train_x=stage1_train_x,
        train_y=stage1_train["y"],
        num_classes=2,
        chans=stage1_train_x.shape[1],
        samples=stage1_train_x.shape[2],
        batch_size=config.batch_size,
        epochs=config.stage1_epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
    )
    overlap_stats = _compute_stage1_overlap_task_accuracy(
        subject_data["test"],
        stage1_model,
        stage1_scaler,
        config,
        device,
    )

    stage2_model = load_or_train_cached_model(
        config=config,
        dataset_tag="bnci2014001",
        subject_id=subject_id,
        stage="stage2",
        model_name=base_model,
        train_x=stage2_train_x,
        train_y=stage2_train["y"],
        num_classes=2,
        chans=stage2_train_x.shape[1],
        samples=stage2_train_x.shape[2],
        batch_size=config.batch_size,
        epochs=config.stage2_epochs,
        lr=config.lr,
        weight_decay=config.weight_decay,
        device=device,
    )

    stage1_pred_map = {}
    for run in test_runs:
        x = stage1_scaler.transform(run.features)
        # logits.shape(nums, 2)
        logits, _ = model_predict(stage1_model, x, device, config.batch_size)
        # print(logits.shape)
        stage1_pred_map[run.run_name] = logits.argmax(axis=1).astype(bool)

    for run in test_runs:
        run.features = stage2_scaler.transform(run.features)

    train_logits, train_feats = model_predict(stage2_model, stage2_train_x, device, config.batch_size)

    baseline_methods = [
        MSPMethod(),
        ODINMethod(config.odin_temperatures, config.odin_epsilons),
        OpenMaxMethod(config.tail_size, config.openmax_alpha),
        GOpenMaxMethod(config.tail_size, config.openmax_alpha, random_state=config.seed),
        EBOMethod(),
        MaxLogitMethod(),
        GradNormMethod(),
        DICEMethod(),
        ReActMethod(),
        VIMMethod(),
        GRAMMethod(),
    ]

    time_plus_methods = [TimePlusMethod(copy.deepcopy(m), history=3) for m in baseline_methods]
    base_methods = baseline_methods + time_plus_methods
    for metric in TEMPORAL_METRICS:
        m = TemporalGRAMMethod(temp_metric=metric)
        m.name = f"{m.name}@{metric}"
        base_methods.append(m)
    # for metric in TEMPORAL_METRICS:
    #     m = TemporaMethod(temp_metric=metric)
    #     m.name = f"{m.name}@{metric}"
    #     base_methods.append(m)
    # for metric in TEMPORAL_METRICS:
    #     m = TemporaEBOMethod(temp_metric=metric)
    #     m.name = f"{m.name}@{metric}"
    #     base_methods.append(m)

    methods = base_methods

    results = []
    per_method_outputs = {}

    for method in methods:
        method = fit_ood_method(
            method,
            stage2_model,
            stage2_train_x,
            stage2_train["y"],
            train_logits,
            train_feats,
            device,
            config.batch_size,
        )

        stage2_pred_map = {}
        stage2_score_map = {}
        tempgram_ablation_score_maps = {}

        for run in test_runs:
            # output = method.predict(stage2_model, run.features, run.state_labels, device, config.batch_size)
            output = method.predict(stage2_model, run.features, device, config.batch_size)
            # print('output.pred.shape',output.pred.shape)
            stage2_pred_map[run.run_name] = output.pred
            stage2_score_map[run.run_name] = output.ood_score
            scores = output.ood_score
            if method.name == 'TempGRAM@second_order_l2':
                for ablation_name, ablation_scores in build_tempgram_ablation_scores(output.extra).items():
                    tempgram_ablation_score_maps.setdefault(ablation_name, {})[run.run_name] = ablation_scores
            labels = run.ood_labels

            mean_ood = scores[labels == 1].mean() if np.any(labels == 1) else float("nan")
            mean_id = scores[labels == 0].mean() if np.any(labels == 0) else float("nan")
            mean_idle = scores[labels == -1].mean() if np.any(labels == -1) else float("nan")

            # plot_ood_score_density(
            #     scores=scores,
            #     labels=labels,
            #     save_path=Path(config.output_root) / "results" / "score_density" / f"{base_model}_A{subject_id:02d}_{method.name}_{run.run_name}.png",
            #     title=f"{base_model} | A{subject_id:02d} | {method.name} | {run.run_name}",
            # )

        # threshold_info = select_threshold(val_runs, stage1_pred_map, stage2_score_map, config)
        window_metrics = aggregate_window_metrics(
            test_runs,
            stage1_pred_map,
            stage2_pred_map,
            stage2_score_map,
            0.135,
        )
        if plot_timeline:
            for run in test_runs:
                plot_window_timeline(
                    run=run,
                    stage1_pred=stage1_pred_map[run.run_name],
                    stage2_score=stage2_score_map[run.run_name],
                    tau=0.135,
                    save_path=Path(config.output_root) / "results" / "window_timeline" / f"{base_model}_A{subject_id:02d}_{method.name}_{run.run_name}.png",
                    title=f"{base_model} | A{subject_id:02d} | {method.name} | {run.run_name} | tau=0.135",
                )
        # print(window_metrics)
        # tau_scan = plot_tau_vs_auroc(
        #     test_runs,
        #     stage1_pred_map,
        #     stage2_pred_map,
        #     stage2_score_map,
        #     save_path=Path(config.output_root) / "results" / "tau_auroc" / f"{base_model}_A{subject_id:02d}_{method.name}_tau_vs_auroc.png",
        #     title=f"{base_model} | A{subject_id:02d} | {method.name} | tau vs AUROC",
        # )

        event_metrics = evaluate_threshold(test_runs, stage1_pred_map, stage2_score_map, 0.135, config)
        results.append(
            {
                "subject": subject_id,
                "backbone": base_model,
                "method": method.name,
                **window_metrics,
                **event_metrics,
                "tau": 0.135,
            }
        )
        per_method_outputs[method.name] = {
            "threshold": 0.135,
            "window_metrics": window_metrics,
            "event_metrics": event_metrics,
        }

        for ablation_name, ablation_score_map in tempgram_ablation_score_maps.items():
            ablation_window_metrics = aggregate_window_metrics(
                test_runs,
                stage1_pred_map,
                stage2_pred_map,
                ablation_score_map,
                0.135,
            )
            ablation_event_metrics = evaluate_threshold(test_runs, stage1_pred_map, ablation_score_map, 0.135, config)
            results.append(
                {
                    "subject": subject_id,
                    "backbone": base_model,
                    "method": ablation_name,
                    **ablation_window_metrics,
                    **ablation_event_metrics,
                    "tau": 0.135,
                }
            )
            per_method_outputs[ablation_name] = {
                "threshold": 0.135,
                "window_metrics": ablation_window_metrics,
                "event_metrics": ablation_event_metrics,
            }
    # print('results',results)
    # print('per_method_outputs',per_method_outputs)
    # exit(1)

    return results, per_method_outputs, overlap_stats


def build_subject_metric_table(result_df: pd.DataFrame) -> pd.DataFrame:
    if result_df.empty:
        return pd.DataFrame(columns=["Metric", "Approach", "Average"])

    def _pivot(metric_col: str, metric_name: str) -> pd.DataFrame:
        p = result_df.pivot_table(
            index=["backbone", "method"],
            columns="subject",
            values=metric_col,
            aggfunc="mean",
        ).sort_index(axis=1)
        p = p.reset_index()
        p["Approach"] = p["method"] if p["backbone"].nunique() == 1 else (p["backbone"] + "|" + p["method"])

        subject_cols = [c for c in p.columns if isinstance(c, (int, np.integer))]
        p["Average"] = p[subject_cols].mean(axis=1)

        out = p[["Approach", *subject_cols, "Average"]].copy()
        out.insert(0, "Metric", metric_name)
        return out

    auroc_tbl = _pivot("id_vs_ood_auroc", "AUROC")
    fpr95_tbl = _pivot("fpr95", "FPR95")
    spacer = pd.DataFrame([{c: "" for c in auroc_tbl.columns}])
    return pd.concat([auroc_tbl, spacer, fpr95_tbl], ignore_index=True)


def build_temporal_auroc_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    method_map = [
        ("TemporalDensityMethod", "TempDens"),
        ("TemporalGRAMMethod", "TempGRAM"),
        ("TemporaMethod", "Temp"),
        ("TemporaEBOMethod", "TempEBO"),
    ]

    if summary_df.empty:
        return pd.DataFrame(columns=["Method", *TEMPORAL_METRICS])

    method_auroc = summary_df.groupby("method", as_index=False)["id_vs_ood_auroc"].mean()
    rows = []
    for display_name, base_name in method_map:
        row = {"Method": display_name}
        for metric in TEMPORAL_METRICS:
            key = f"{base_name}@{metric}"
            hit = method_auroc[method_auroc["method"] == key]
            row[metric] = float(hit["id_vs_ood_auroc"].iloc[0]) if not hit.empty else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='ranking experiment')
    parser.add_argument('--gpu_id', type=int, default=0, help='gpu ID')
    parser.add_argument('--log', type=str, default=0, help='log')
    parser.add_argument("--cpu_threads", type=int, default=16, help="max CPU threads for numpy/torch/sklearn")
    parser.add_argument("--plot_timeline", action="store_true", help="enable timeline plot generation (CPU heavy)")
    args = parser.parse_args()
    configure_runtime(args.cpu_threads)

    config = ExperimentConfig()
    output_root = Path(config.output_root)
    results_root = output_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    # if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    #     device = torch.device("cuda:2")
    # elif torch.cuda.is_available():
    #     device = torch.device("cuda:0")
    # else:
    #     device = torch.device("cpu")
    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")

    all_results = []
    detailed = {}
    msp_print_lines = []
    overlap_bucket_stats = {}

    for base_model in ["eegnet"]:
        for subject_id in range(1, 10):
            print(f"Running backbone={base_model}, subject=A{subject_id:02d}", flush=True)
            subject_results, subject_detail, subject_overlap_stats = evaluate_subject(
                subject_id,
                base_model,
                config,
                device,
                plot_timeline=args.plot_timeline,
            )
            all_results.extend(subject_results)
            detailed[f"{base_model}_A{subject_id:02d}"] = subject_detail
            _merge_overlap_stats(overlap_bucket_stats, subject_overlap_stats)
            msp_row = next((row for row in subject_results if row["method"] == "MSP"), None)
            if msp_row is not None:
                msp_print_lines.append(
                    f"sub-{subject_id}: task_acc={msp_row['task_acc']:.4f}, id_cls_acc={msp_row['id_cls_acc']:.4f}"
                )

    if overlap_bucket_stats:
        print("Stage1 overlap-window task recognition accuracy:", flush=True)
        num_bins = int(round(config.window_seconds / OVERLAP_BIN_STEP_SECONDS))
        for idx in range(1, num_bins + 1):
            bucket = round(idx * OVERLAP_BIN_STEP_SECONDS, 3)
            payload = overlap_bucket_stats.get(bucket, {"hits": 0, "total": 0})
            total = payload["total"]
            hits = payload["hits"]
            acc = (hits / total) if total > 0 else float("nan")
            print(
                f"task_seconds={bucket:.3f}s | task_pred_acc={acc:.4f} | hits={hits} | total={total}",
                flush=True,
            )

    if msp_print_lines:
        print("MSP per-subject metrics:", flush=True)
        for line in msp_print_lines:
            print(line, flush=True)

    result_df = pd.DataFrame(all_results)
    metric_columns = ["id_cls_acc", "id_vs_ood_auroc", "fpr95"]
    summary_df = result_df.groupby(["backbone", "method"], as_index=False)[metric_columns].mean()
    tempgram_ablation_df = result_df[
        result_df["method"].eq("TempGRAM@second_order_l2")
        | result_df["method"].str.startswith("TempGRAM-ablate:", na=False)
    ][["subject", "backbone", "method", "id_vs_ood_auroc", "fpr95"]].copy()
    tempgram_ablation_summary_df = tempgram_ablation_df.groupby(
        ["backbone", "method"],
        as_index=False,
    )[["id_vs_ood_auroc", "fpr95"]].mean()
    temporal_auroc_df = build_temporal_auroc_table(summary_df)
    subject_table_df = build_subject_metric_table(result_df)

    subject_table_df.to_csv(results_root / f"{args.log}_bnci2014001_subject_results.csv", index=False)
    summary_df.to_csv(results_root / f"{args.log}_bnci2014001_summary.csv", index=False)
    tempgram_ablation_df.to_csv(results_root / f"{args.log}_bnci2014001_tempgram_ablation_auroc.csv", index=False)
    tempgram_ablation_summary_df.to_csv(results_root / f"{args.log}_bnci2014001_tempgram_ablation_summary.csv", index=False)
    temporal_auroc_df.to_csv(results_root / f"{args.log}_bnci2014001_temporal_auroc_matrix.csv", index=False)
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
        "## Temporal AUROC (4x9)",
        "",
        temporal_auroc_df.to_string(index=False),
        "",
        "## TempGRAM Ablation AUROC",
        "",
        tempgram_ablation_summary_df.to_string(index=False),
        "",
        "## Output Files",
        "",
        "- `results/bnci2014001_subject_results.csv`",
        "- `results/bnci2014001_summary.csv`",
        "- `results/bnci2014001_tempgram_ablation_auroc.csv`",
        "- `results/bnci2014001_tempgram_ablation_summary.csv`",
        "- `results/bnci2014001_temporal_auroc_matrix.csv`",
        "- `results/bnci2014001_details.json`",
    ]
    (output_root / "README.md").write_text("\n".join(report_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
