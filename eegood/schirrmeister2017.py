from dataclasses import dataclass
from typing import Dict, List, Tuple

import mne
import numpy as np
from moabb.datasets import Schirrmeister2017
import warnings
warnings.filterwarnings("ignore")
mne.set_log_level("ERROR")  

STATE_IGNORE = -1
STATE_IDLE = 0
STATE_LEFT = 1
STATE_RIGHT = 2
STATE_FEET = 3
STATE_TONGUE = 4
STATE_REST = 5

ID_STATES = {STATE_LEFT, STATE_RIGHT}
OOD_STATES = {STATE_FEET}

# MOABB Schirrmeister2017 event mapping:
# right_hand=1, left_hand=2, rest=3, feet=4
EVENT_TO_STATE = {
    1: STATE_RIGHT,
    2: STATE_LEFT,
    3: STATE_REST,
    4: STATE_FEET,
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
    n_samples: int,
    trials: np.ndarray,
    labels: np.ndarray,
    fs: int,
    stable_offset_seconds: float,
    active_duration_seconds: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    sample_labels = np.full(n_samples, STATE_IDLE, dtype=np.int16)
    boundaries: List[int] = []
    ood_events: List[Tuple[int, int]] = []

    stable_offset = int(round(stable_offset_seconds * fs))
    active_duration = int(round(active_duration_seconds * fs))
    ignore_tail = int(round(0.5 * fs))

    for cue_onset, label in zip(trials, labels):
        cue_onset = int(cue_onset)
        stable_start = cue_onset + stable_offset
        active_end = min(n_samples, cue_onset + active_duration)
        boundaries.extend([stable_start, active_end])

        state = EVENT_TO_STATE.get(int(label), STATE_IGNORE)
        if state == STATE_IGNORE:
            sample_labels[cue_onset:active_end] = STATE_IGNORE
            continue

        # Exclude rest trials from train/eval windows.
        if state == STATE_REST:
            sample_labels[cue_onset:active_end] = STATE_IDLE
            continue

        if stable_start >= active_end:
            continue
        sample_labels[stable_start:active_end] = state
        # sample_labels[stable_start:stable_start + ignore_tail] = STATE_IGNORE
        sample_labels[active_end:active_end + ignore_tail] = STATE_IGNORE

        if state in OOD_STATES:
            ood_events.append((stable_start, active_end))

    return sample_labels, np.asarray(sorted(set(boundaries)), dtype=np.int32), ood_events


def _load_run(raw: mne.io.BaseRaw, subject_id: int, run_name: str, config) -> RunRecord:
    signal = raw.get_data(picks="eeg").astype(np.float64)
    signal = mne.filter.filter_data(
        data=signal,      # MNE 习惯 (n_channels, n_times)
        sfreq=500,
        l_freq=8.0,
        h_freq=32.0,
        verbose=False
    ).astype(np.float64)
    signal = mne.filter.resample(
        signal,
        down=2,
        npad="auto",
        verbose=False
    ).T

    events = _extract_events(raw)
    trials = events[:, 0].astype(int)
    labels = events[:, 2].astype(int)
    trials = np.round(trials / 2).astype(int)

    fs = int(raw.info["sfreq"])/2
    if fs != config.fs:
        raise ValueError(f"Unexpected sampling rate {fs} for subject {subject_id} run {run_name}")

    sample_labels, boundaries, ood_events = _build_sample_labels(
        signal.shape[0],
        trials,
        labels,
        fs,
        config.stable_offset_seconds,
        config.active_duration_seconds,
    )
    return RunRecord(
        subject_id=subject_id,
        session="session0",
        run_name=run_name,
        signal=signal,
        sample_labels=sample_labels,
        stable_boundaries=boundaries,
        ood_events=ood_events,
    )


def load_subject_data(dataset_root: str, subject_id: int, config) -> Dict[str, List[RunRecord]]:
    dataset = Schirrmeister2017()
    subject_data = dataset.get_data(subjects=[subject_id])[subject_id]
    session_data = subject_data["0"]
    print(session_data)

    if "0train" not in session_data or "1test" not in session_data:
        raise RuntimeError("Unexpected Schirrmeister2017 run keys; expected '0train' and '1test'.")

    train_run = _load_run(session_data["0train"], subject_id, "session0_run0train", config)
    test_run = _load_run(session_data["1test"], subject_id, "session0_run1test", config)
    return {"train": [train_run], "test": [test_run]}

