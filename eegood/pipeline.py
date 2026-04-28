from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import mne

STATE_IGNORE = -1
STATE_IDLE = 0
STATE_LEFT = 1
STATE_RIGHT = 2

@dataclass
class RunWindows:
    subject_id: int
    split: str
    run_name: str
    features: np.ndarray
    state_labels: np.ndarray
    task_labels: np.ndarray
    id_labels: np.ndarray
    ood_labels: np.ndarray
    transition_mask: np.ndarray
    window_starts: np.ndarray
    window_ends: np.ndarray
    true_ood_events: List

@dataclass
class RunRecord:
    subject_id: int
    session: str
    run_name: str
    signal: np.ndarray
    sample_labels: np.ndarray
    stable_boundaries: np.ndarray
    ood_events: List[Tuple[int, int]]

def build_run_windows(runs: List[RunRecord], split: str, config, data_name: str) -> List[RunWindows]:
    if data_name == 'bnci':
        STATE_FEET = 3
        STATE_TONGUE = 4
        ID_STATES = {STATE_LEFT, STATE_RIGHT}
        OOD_STATES = {STATE_FEET,STATE_TONGUE}  
    elif data_name == 'zhou':
        STATE_FEET = 3
        ID_STATES = {STATE_LEFT, STATE_RIGHT}
        OOD_STATES = {STATE_FEET}
    elif data_name == 'weibo':
        STATE_HANDS = 3
        STATE_FEET = 4
        STATE_LEFT_HAND_RIGHT_FOOT = 5
        STATE_RIGHT_HAND_LEFT_FOOT = 6
        ID_STATES = {STATE_LEFT, STATE_RIGHT, STATE_HANDS, STATE_FEET}
        OOD_STATES = {STATE_LEFT_HAND_RIGHT_FOOT, STATE_RIGHT_HAND_LEFT_FOOT}
    elif data_name == 'schirrmeister':
        STATE_FEET = 3
        ID_STATES = {STATE_LEFT, STATE_RIGHT}
        OOD_STATES = {STATE_FEET}
    bundles = []
    win = config.window_size
    step = config.step_size

    for run in runs:
        starts = np.arange(0, run.signal.shape[0] - win + 1, step, dtype=np.int32)
        ends = starts + win
        feature_list = []
        state_labels = []
        task_labels = []
        id_labels = []
        ood_labels = []
        kept_starts = []
        kept_ends = []
        transition_mask = []

        for s, e in zip(starts, ends):
            segment = run.sample_labels[s:e]
            if np.any(segment == STATE_IGNORE):
                continue

            valid = segment[segment >= 0]

            counts = np.bincount(valid, minlength=5)
            majority = int(np.argmax(counts))
            ratio = float(counts[majority] / segment.size)
            if ratio < 1:
                continue
            signal = run.signal[s:e].T.astype(np.float64, copy=False)
            feature_list.append(signal)
            kept_starts.append(s)
            kept_ends.append(e)
            state_labels.append(majority)
            task_labels.append(0 if majority == STATE_IDLE else 1)

            if majority in ID_STATES:
                id_labels.append(majority-1)
                ood_labels.append(0)
            elif majority in OOD_STATES:
                id_labels.append(-1)
                ood_labels.append(1)
            else:
                id_labels.append(-1)
                ood_labels.append(-1)

            transition_mask.append(np.any((s < run.stable_boundaries) & (run.stable_boundaries <= e)))

        if feature_list:
            features = np.stack(feature_list, axis=0)
        else:
            signal_chans = run.signal.shape[1]
            features = np.empty((0, signal_chans, win), dtype=np.float16)
            print('error')
            exit(1)

        bundles.append(
            RunWindows(
                subject_id=run.subject_id,
                split=split,
                run_name=run.run_name,
                features=features,
                state_labels=np.asarray(state_labels, dtype=np.int16),
                task_labels=np.asarray(task_labels, dtype=np.int16),
                id_labels=np.asarray(id_labels, dtype=np.int16),
                ood_labels=np.asarray(ood_labels, dtype=np.int16),
                transition_mask=np.asarray(transition_mask, dtype=bool),
                window_starts=np.asarray(kept_starts, dtype=np.int32),
                window_ends=np.asarray(kept_ends, dtype=np.int32),
                true_ood_events=run.ood_events,
            )
        )
    return bundles


def collect_stage1_data(run_windows: List[RunWindows]) -> Dict[str, np.ndarray]:
    xs, ys = [], []
    for run in run_windows:
        if run.features.shape[0] == 0:
            continue
        xs.append(run.features)
        ys.append(run.task_labels)

    return {"x": np.concatenate(xs, axis=0), "y": np.concatenate(ys, axis=0)}


def collect_stage2_data(run_windows: List[RunWindows]) -> Dict[str, np.ndarray]:
    xs, ys = [], []
    for run in run_windows:
        mask = run.id_labels >= 0
        if not np.any(mask):
            continue
        xs.append(run.features[mask])
        ys.append(run.id_labels[mask])
    return {"x": np.concatenate(xs, axis=0), "y": np.concatenate(ys, axis=0)}


@torch.no_grad()
def model_predict(model, x: np.ndarray, device: torch.device, batch_size: int):
    logits_list = []
    feat_list = []
    tensor = torch.from_numpy(x.astype(np.float32))

    for start in range(0, tensor.shape[0], batch_size):
        batch = tensor[start:start + batch_size].to(device)
        logits, feats = model(batch, return_features=True)
        logits_list.append(logits.cpu().numpy())
        feat_list.append(feats.cpu().numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(feat_list, axis=0)
