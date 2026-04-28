from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import mne
import numpy as np
import pandas as pd


STATE_IGNORE = -1
STATE_IDLE = 0
STATE_LEFT = 1
STATE_RIGHT = 2
STATE_FEET = 3
STATE_TONGUE = 4

ID_STATES = {STATE_LEFT, STATE_RIGHT}
OOD_STATES = {STATE_FEET}

TRIAL_TYPE_TO_STATE = {
    "left_hand": STATE_LEFT,
    "right_hand": STATE_RIGHT,
    "feet": STATE_FEET,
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


def _build_sample_labels(
    n_samples: int,
    events: pd.DataFrame,
    fs: int,
    stable_offset_seconds: float,
    active_duration_seconds: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    sample_labels = np.full(n_samples, STATE_IDLE, dtype=np.int16)
    boundaries: List[int] = []
    ood_events: List[Tuple[int, int]] = []

    stable_offset = int(round(stable_offset_seconds * fs))
    active_duration = int(round(active_duration_seconds * fs))

    for event in events.itertuples(index=False):
        state = TRIAL_TYPE_TO_STATE[str(event.trial_type)]
        cue_onset = int(event.sample)
        stable_start = cue_onset + stable_offset
        active_end = min(n_samples, cue_onset + active_duration)

        boundaries.extend([stable_start, active_end])
        if stable_start >= active_end:
            continue

        sample_labels[cue_onset:stable_start] = STATE_IGNORE
        sample_labels[stable_start:active_end] = state
        sample_labels[active_end:int(active_end + 0.5 * fs)] = STATE_IGNORE

        if state in OOD_STATES:
            ood_events.append((stable_start, active_end))

    return sample_labels, np.asarray(sorted(set(boundaries)), dtype=np.int32), ood_events


def _load_run_file(
    edf_path: Path,
    event_path: Path,
    subject_id: int,
    session: str,
    run_idx: int,
    config,
) -> RunRecord:
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose="ERROR")
    signal = raw.get_data().T.astype(np.float64)
    fs = int(raw.info["sfreq"])
    if fs != config.fs:
        raise ValueError(f"Unexpected sampling rate {fs} in {edf_path}")

    events = pd.read_csv(event_path, sep="\t")
    sample_labels, boundaries, ood_events = _build_sample_labels(
        signal.shape[0],
        events,
        fs,
        config.stable_offset_seconds,
        config.active_duration_seconds,
    )

    signal = mne.filter.filter_data(
        data=signal.T,      # MNE 习惯 (n_channels, n_times)
        sfreq=250,
        l_freq=8.0,
        h_freq=32.0,
        verbose=False
    ).T.astype(np.float32)

    return RunRecord(
        subject_id=subject_id,
        session=session,
        run_name=f"{session}_run{run_idx}",
        signal=signal,
        sample_labels=sample_labels,
        stable_boundaries=boundaries,
        ood_events=ood_events,
    )


def _load_session_runs(subject_root: Path, subject_id: int, session_idx: int, config) -> List[RunRecord]:
    eeg_root = subject_root / f"ses-{session_idx}" / "eeg"
    runs: List[RunRecord] = []

    for run_idx in range(2):
        pattern = f"sub-{subject_id}_ses-{session_idx}_task-imagery_run-{run_idx}_*_eeg.edf"
        edf_files = sorted(eeg_root.glob(pattern))
        if len(edf_files) != 1:
            raise FileNotFoundError(f"Expected one EDF for {pattern}, found {len(edf_files)}")

        edf_path = edf_files[0]
        event_path = edf_path.with_name(edf_path.name.replace("_eeg.edf", "_events.tsv"))
        if not event_path.exists():
            raise FileNotFoundError(f"Missing event file: {event_path}")

        runs.append(
            _load_run_file(
                edf_path,
                event_path,
                subject_id,
                f"session{session_idx}",
                run_idx,
                config,
            )
        )
    return runs


def _split_runs(
    session0_runs: List[RunRecord],
    session1_runs: List[RunRecord],
    session2_runs: List[RunRecord],
) -> Dict[str, List[RunRecord]]:
    train_runs = session0_runs + session1_runs
    test_runs = session2_runs
    return {"train": train_runs, "test": test_runs}


def load_subject_data(dataset_root: str, subject_id: int, config) -> Dict[str, List[RunRecord]]:
    root = Path(dataset_root) / f"sub-{subject_id}" / f"sub-{subject_id}"
    session0_runs = _load_session_runs(root, subject_id, 0, config)
    session1_runs = _load_session_runs(root, subject_id, 1, config)
    session2_runs = _load_session_runs(root, subject_id, 2, config)
    return _split_runs(session0_runs, session1_runs, session2_runs)
