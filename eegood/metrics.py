from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    # print(f"labels 长度: {len(labels)}, 分数长度: {len(scores)}")
    # print(f"scores 中有 NaN 数量: {np.isnan(scores).sum()}")
    # print(f"scores 中有 Inf 数量: {np.isinf(scores).sum()}")
    if labels.size == 0 or np.unique(labels).size < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_fpr95(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.size == 0 or scores.size == 0:
        return float("nan")

    ood_scores = scores[labels == 1]
    id_scores = scores[labels == 0]
    if ood_scores.size == 0 or id_scores.size == 0:
        return float("nan")

    # Higher score means more likely OOD; TPR=95% on OOD => threshold at 5th percentile of OOD scores.
    tau = float(np.quantile(ood_scores, 0.05))
    return float(np.mean(id_scores > tau))


def generate_alarm_events(
    window_end_samples: np.ndarray,
    hit_mask: np.ndarray,
    k_consecutive: int,
    window_size: int,
) -> List[Dict[str, int]]:
    events: List[Dict[str, int]] = []
    streak = 0
    active_event = None

    for end_sample, hit in zip(window_end_samples, hit_mask):
        if hit:
            streak += 1
            if streak >= k_consecutive:
                if active_event is None:
                    active_event = {
                        "start": int(end_sample),
                        "end": int(end_sample),
                        "detect": int(end_sample),
                    }
                else:
                    active_event["end"] = int(end_sample)
        else:
            streak = 0
            if active_event is not None:
                events.append(active_event)
                active_event = None

    if active_event is not None:
        events.append(active_event)

    if not events:
        return events

    merged = [events[0]]
    for event in events[1:]:
        if event["start"] - merged[-1]["end"] < window_size:
            merged[-1]["end"] = event["end"]
        else:
            merged.append(event)
    return merged


def match_events(
    predicted_events: List[Dict[str, int]],
    true_events: List[Tuple[int, int]],
) -> Tuple[int, int, int, List[float], int]:
    matched_true = set()
    matched_pred = set()
    latencies = []

    for pred_idx, pred in enumerate(predicted_events):
        for true_idx, (true_start, true_end) in enumerate(true_events):
            if true_idx in matched_true:
                continue
            overlap = not (pred["end"] < true_start or pred["start"] > true_end)
            if overlap:
                matched_true.add(true_idx)
                matched_pred.add(pred_idx)
                latencies.append(max(0.0, pred["detect"] - true_start))
                break

    tp = len(matched_true)
    fp = len(predicted_events) - len(matched_pred)
    fn = len(true_events) - len(matched_true)
    return tp, fp, fn, latencies, len(predicted_events)


def summarize_event_metrics(
    run_results: List[Dict],
    fs: int,
) -> Dict[str, float]:
    tp = fp = fn = 0
    latencies = []
    false_alarm_count = 0
    non_ood_duration = 0

    for result in run_results:
        tp += result["tp"]
        fp += result["fp"]
        fn += result["fn"]
        latencies.extend(result["latencies"])
        false_alarm_count += result["fp"]
        # non_ood_duration += result["non_ood_samples"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_latency = float(np.mean(latencies) / fs) if latencies else float("nan")
    fa_per_min = false_alarm_count / (non_ood_duration / fs / 60.0) if non_ood_duration > 0 else float("nan")

    return {
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "mean_latency_sec": mean_latency,
        "fa_per_min": fa_per_min,
    }
