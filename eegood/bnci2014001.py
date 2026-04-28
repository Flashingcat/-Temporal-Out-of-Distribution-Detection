from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
# from config import ExperimentConfig
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat
from sklearn.manifold import TSNE
import mne


STATE_IGNORE = -1
STATE_IDLE = 0
STATE_LEFT = 1
STATE_RIGHT = 2
STATE_FEET = 3
STATE_TONGUE = 4

ID_STATES = {STATE_LEFT, STATE_RIGHT}
OOD_STATES = {STATE_FEET,STATE_TONGUE}


@dataclass
class RunRecord:
    subject_id: int
    session: str
    run_name: str
    signal: np.ndarray
    sample_labels: np.ndarray
    stable_boundaries: np.ndarray
    ood_events: List[Tuple[int, int]]


def _load_session_file(file_path: Path, subject_id: int, session: str, config) -> List[RunRecord]:
    mat = loadmat(str(file_path), squeeze_me=False, struct_as_record=False)
    data = mat["data"]
    runs: List[RunRecord] = []
    # import mne

    # raw = mne.io.read_raw_gdf(file_path, preload=True)
    # data = raw.get_data()
    # print(data.shape)   # (通道数, 时间点数)
    # events, event_id = mne.events_from_annotations(raw)

    # print(event_id)   # 先看一下映射
    # print(events[:10])
    # exit(1)
    if subject_id == 4 and session == 'session1':
        cut = 1
    else:
        cut =3
    for run_idx in range(cut, data.shape[1]):
        obj = data[0, run_idx][0, 0]
        signal = np.asarray(obj.X, dtype=np.float64)[:, :22]
        signal = mne.filter.filter_data(
            data=signal.T,      # MNE 习惯 (n_channels, n_times)
            sfreq=250,
            l_freq=8.0,
            h_freq=32.0,
            verbose=False
        ).T.astype(np.float32)
        # print('signal:',signal.shape)
        trials = np.asarray(obj.trial).ravel().astype(int)
        # print('trials:',trials)
        labels = np.asarray(obj.y).ravel().astype(int)
        # print('labels:',labels)
        artifacts = np.asarray(obj.artifacts).ravel().astype(int)
        # print('artifacts',artifacts)
        fs = int(np.asarray(obj.fs).ravel()[0])
        if fs != 250:
            raise ValueError(f"Unexpected sampling rate {fs} in {file_path}")
        sample_labels, boundaries, ood_events = _build_sample_labels(
            signal,
            signal.shape[0],
            trials,
            labels,
            artifacts,
            fs,
            config.stable_offset_seconds,
            config.active_duration_seconds
        )
        runs.append(
            RunRecord(
                subject_id=subject_id,
                session=session,
                run_name=f"{session}_run{run_idx}",
                signal=signal,
                sample_labels=sample_labels,
                stable_boundaries=boundaries,
                ood_events=ood_events,
            )
        )
    return runs


def _build_sample_labels(
    signal,
    n_samples: int,
    trials: np.ndarray,
    labels: np.ndarray,
    artifacts: np.ndarray,
    fs: int,
    stable_offset_seconds: float,
    active_duration_seconds: float,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    sample_labels = np.full(n_samples, STATE_IDLE, dtype=np.int16)
    boundaries: List[int] = []
    ood_events: List[Tuple[int, int]] = []
    stable_offset = int(round(stable_offset_seconds * fs))
    active_duration = int(round(active_duration_seconds * fs))

    for cue_onset, label, artifact in zip(trials, labels, artifacts):
        cue_onset = int(cue_onset) - 1
        stable_start = cue_onset + stable_offset
        active_end = min(n_samples, cue_onset + active_duration)
        # print(stable_start,active_end)
        boundaries.extend([int(stable_start), active_end])
        if stable_start >= active_end:
            continue
        if int(artifact) == 1:
            sample_labels[cue_onset : int(cue_onset + 7 * fs)] = STATE_IGNORE
            continue
        sample_labels[int(stable_start) : active_end] = int(label)
        #中间态内容
        # sample_labels[stable_start : int(stable_start + 0.5 * fs)] = STATE_IGNORE
        sample_labels[int(stable_start + 4 * fs) : int(stable_start + 4.5 * fs)] = STATE_IGNORE
        if int(label) in OOD_STATES:
            ood_events.append((int(stable_start), active_end))

    return sample_labels, np.asarray(sorted(set(boundaries)), dtype=np.int32), ood_events


def _split_runs(session_t: List[RunRecord], session_e: List[RunRecord]) -> Dict[str, List[RunRecord]]:
    idle_runs = [run for run in session_t if run.stable_boundaries.size == 0]
    task_runs = [run for run in session_t if run.stable_boundaries.size > 0]
    # print(len(idle_runs))
    # print(len(task_runs))
    idle_train = idle_runs[:-1] if len(idle_runs) > 1 else idle_runs
    # print(idle_train,idle_val)
    task_train = task_runs

    train_runs = idle_train + task_train
    # for run in session_e:
    #     run.signal = np.random.normal(
    #         loc=run.signal.mean(),
    #         scale=run.signal.std(),
    #         size=run.signal.shape
    #     ).astype(np.float32)
    test_runs = session_e
    return {"train": train_runs, "test": test_runs}


def load_subject_data(dataset_root: str, subject_id: int, config) -> Dict[str, List[RunRecord]]:
    root = Path(dataset_root)
    prefix = f"A{subject_id:02d}"
    session_t = _load_session_file(root / f"{prefix}T.mat", subject_id, "session1", config)
    session_e = _load_session_file(root / f"{prefix}E.mat", subject_id, "session2", config)
    return _split_runs(session_t, session_e)


def _visualize_session_tsne(
    subject_id: int,
    session_t: List[RunRecord],
    session_e: List[RunRecord],
    output_root: Path,
) -> None:
    flat_signals = []
    session_labels = []
    run_labels = []

    for session_name, runs in (("session_t", session_t), ("session_e", session_e)):
        for run in runs:
            flat_signals.append(run.signal.reshape(-1).astype(np.float32, copy=False))
            session_labels.append(session_name)
            run_labels.append(run.run_name)

    if len(flat_signals) < 2:
        return

    features = np.stack(flat_signals, axis=0)
    perplexity = min(5, features.shape[0] - 1)
    if perplexity < 1:
        return

    embedding = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=42,
    ).fit_transform(features)

    session_labels = np.asarray(session_labels)
    color_map = {"session_t": "#1f77b4", "session_e": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, 6))

    for session_name in ("session_t", "session_e"):
        mask = session_labels == session_name
        if not np.any(mask):
            continue
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=60,
            alpha=0.85,
            c=color_map[session_name],
            label=session_name,
        )

    for x_coord, y_coord, run_name in zip(embedding[:, 0], embedding[:, 1], run_labels):
        ax.text(x_coord, y_coord, run_name, fontsize=8, alpha=0.8)

    ax.set_title(f"BNCI2014001 A{subject_id:02d} session_t vs session_e t-SNE")
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()

    output_root.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_root / f"A{subject_id:02d}_session_tsne.png", dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    config = ExperimentConfig()
    output_root = Path("/mnt/data3/lch/OOD/EEGOOD/results/session_tsne")
    for subject_id in range(9):
        subject_id = subject_id+1
        prefix = f"A{subject_id:02d}"
        session_t = _load_session_file(f"/mnt/data3/lch/OOD/EEG dataset/BNCI2014001/{prefix}T.mat", subject_id, "session1", config)
        session_e = _load_session_file(f"/mnt/data3/lch/OOD/EEG dataset/BNCI2014001/{prefix}E.mat", subject_id, "session2", config)
        _visualize_session_tsne(subject_id, session_t, session_e, output_root)
        _split_runs(session_t, session_e)
        # _load_session_file(f"/mnt/data3/lch/OOD/EEG dataset/BCI Competition IV-2a/{prefix}T.gdf", subject_id, "session1")
