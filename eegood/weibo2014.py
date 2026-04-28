from dataclasses import dataclass
from typing import Dict, List, Tuple

import mne
import numpy as np
from moabb.datasets import Weibo2014


STATE_IGNORE = -1
STATE_IDLE = 0
STATE_LEFT = 1
STATE_RIGHT = 2
STATE_HANDS = 3
STATE_FEET = 4
STATE_LEFT_HAND_RIGHT_FOOT = 5
STATE_RIGHT_HAND_LEFT_FOOT = 6

ID_STATES = {STATE_LEFT, STATE_RIGHT, STATE_HANDS, STATE_FEET}
OOD_STATES = {STATE_LEFT_HAND_RIGHT_FOOT, STATE_RIGHT_HAND_LEFT_FOOT}

EVENT_TO_STATE = {
    1: STATE_LEFT,
    2: STATE_RIGHT,
    3: STATE_HANDS,
    4: STATE_FEET,
    5: STATE_LEFT_HAND_RIGHT_FOOT,
    6: STATE_RIGHT_HAND_LEFT_FOOT,
}


@dataclass
class RunRecord:
    subject_id: int
    session: str
    run_name: str
    signal: np.ndarray
    sample_labels: np.ndarray
    stable_boundaries: np.ndarray
    ood_events: List[Tuple[int, int]]


def _extract_events(raw: mne.io.BaseRaw) -> np.ndarray:
    stim_picks = mne.pick_types(raw.info, stim=True)
    if len(stim_picks) > 0:
        return mne.find_events(raw, shortest_event=1, verbose="ERROR")

    events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
    if len(event_id) == 0:
        raise ValueError("No events found in raw object.")
    return events


def _build_sample_labels(
    signal,
    n_samples: int,
    trials: np.ndarray,
    labels: np.ndarray,
    fs: int,
    stable_offset_seconds: float,
    active_duration_seconds: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    sample_labels = np.full(n_samples, STATE_IGNORE, dtype=np.int16)
    boundaries: List[int] = []
    ood_events: List[Tuple[int, int]] = []

    stable_offset = int(round(stable_offset_seconds * fs))
    active_duration = int(round(active_duration_seconds * fs))
    ignore_tail = int(round(0.5 * fs))

    for cue_onset, label in zip(trials, labels):
        cue_onset = int(cue_onset)
        stable_start = cue_onset + stable_offset
        active_end = min(n_samples, cue_onset + active_duration)

        state = EVENT_TO_STATE.get(int(label), STATE_IGNORE)
        if state == STATE_IGNORE:
            sample_labels[cue_onset:active_end] = STATE_IGNORE
            continue

        boundaries.extend([stable_start, active_end])
        if stable_start >= active_end:
            continue

        sample_labels[cue_onset:stable_start] = STATE_IDLE
        sample_labels[stable_start:active_end] = state
        sample_labels[active_end:active_end + 1 * fs] = STATE_IDLE
        sample_labels[active_end:active_end + ignore_tail] = STATE_IGNORE
        # sample_labels[stable_start - ignore_tail:stable_start] = STATE_IGNORE
        signal[cue_onset:cue_onset+8*fs] = mne.filter.filter_data(
            data=signal[cue_onset:cue_onset+8*fs].T,      # MNE 习惯 (n_channels, n_times)
            sfreq=fs,
            l_freq=8.0,
            h_freq=32.0,
            verbose=False
        ).T.astype(np.float32)

        if state in OOD_STATES:
            ood_events.append((stable_start, active_end))

    return signal, sample_labels, np.asarray(sorted(set(boundaries)), dtype=np.int32), ood_events


def _split_one_run(
    signal: np.ndarray,
    trials: np.ndarray,
    labels: np.ndarray,
    subject_id: int,
    fs: int,
    config,
) -> Dict[str, List[RunRecord]]:
    trial_idx = np.arange(trials.shape[0])
    trial_idx = trial_idx[:480]

    #不要静息态数据
    signal = signal[:trials[480]].astype(np.float64)
    split_count = int(len(trial_idx) * 0.8) 
    split_trial_idx = trial_idx[split_count - 1]
    signal_split_point = trials[split_trial_idx + 1]

    train_signal = signal[:signal_split_point]
    train_trails = trials[:split_trial_idx + 1]
    train_label = labels[:split_trial_idx + 1]

    test_signal = signal[signal_split_point:trials[480]]
    test_trails = trials[split_trial_idx + 1:480]-signal_split_point
    test_label = labels[split_trial_idx + 1:480]

    train_signal, train_labels, train_boundaries, train_ood = _build_sample_labels(
        train_signal,
        train_signal.shape[0],
        train_trails,
        train_label,
        fs,
        config.stable_offset_seconds,
        config.active_duration_seconds,
    )
    test_signal, test_labels, test_boundaries, test_ood = _build_sample_labels(
        test_signal,
        test_signal.shape[0],
        test_trails,
        test_label,
        fs,
        config.stable_offset_seconds,
        config.active_duration_seconds,
    )

    train_run = RunRecord(
        subject_id=subject_id,
        session="session1",
        run_name="session1_run0",
        signal=train_signal,
        sample_labels=train_labels,
        stable_boundaries=train_boundaries,
        ood_events=train_ood,
    )
    test_run = RunRecord(
        subject_id=subject_id,
        session="session2",
        run_name="session2_run0",
        signal=test_signal,
        sample_labels=test_labels,
        stable_boundaries=test_boundaries,
        ood_events=test_ood,
    )
    return {"train": [train_run], "test": [test_run]}


def load_subject_data(dataset_root: str, subject_id: int, config) -> Dict[str, List[RunRecord]]:
    dataset = Weibo2014()
    subject_data = dataset.get_data(subjects=[subject_id])[subject_id]
    all_runs = []
    for session_name in sorted(subject_data.keys()):
        session_runs = subject_data[session_name]
        for run_name in sorted(session_runs.keys()):
            all_runs.append(session_runs[run_name])

    if len(all_runs) == 0:
        raise RuntimeError(f"No runs found for subject {subject_id}")

    raw = all_runs[0]
    signal = raw.get_data(picks="eeg").T.astype(np.float32)
    events = _extract_events(raw)
    trials = events[:, 0].astype(int)
    labels = events[:, 2].astype(int)

    fs = int(raw.info["sfreq"])
    if fs != config.fs:
        raise ValueError(f"Unexpected sampling rate {fs} for subject {subject_id}")

    return _split_one_run(signal, trials, labels, subject_id, fs, config)
