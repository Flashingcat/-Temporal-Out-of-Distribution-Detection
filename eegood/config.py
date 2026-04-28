from dataclasses import dataclass, field


@dataclass
class ExperimentConfig:
    dataset_root: str = "/mnt/data3/lch/OOD/EEG dataset/BNCI2014001"
    output_root: str = "/mnt/data3/lch/OOD/EEGOOD"
    fs: int = 250
    eeg_channels: int = 22
    window_seconds: float = 2.0
    step_seconds: float = 0.125
    purity_threshold: float = 0.9
    stable_offset_seconds: float = 2.0
    active_duration_seconds: float = 6.0
    k_consecutive: int = 5
    max_false_alarms_per_min: float = 1.0
    bands: tuple = ((4, 8), (8, 13), (13, 30), (30, 40))
    batch_size: int = 64
    stage1_epochs: int = 50
    stage2_epochs: int = 50
    lr: float = 1e-3
    weight_decay: float = 1e-4
    tail_size: int = 20
    openmax_alpha: int = 2
    tta_disagreement_weight: float = 0.5
    seed: int = 42

    @property
    def window_size(self) -> int:
        return int(round(self.window_seconds * self.fs))

    @property
    def step_size(self) -> int:
        return max(1, int(round(self.step_seconds * self.fs)))
