from dataclasses import dataclass

import numpy as np


def extract_log_bandpower(windows: np.ndarray, fs: int, bands) -> np.ndarray:
    x = windows.astype(np.float32)
    x = x - x.mean(axis=-1, keepdims=True)
    taper = np.hanning(x.shape[-1]).astype(np.float32)
    x = x * taper[None, None, :]
    fft = np.fft.rfft(x, axis=-1)
    psd = (np.abs(fft) ** 2) / x.shape[-1]
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)

    feature_blocks = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if not np.any(mask):
            feature_blocks.append(np.zeros((x.shape[0], x.shape[1]), dtype=np.float32))
        else:
            band_power = psd[:, :, mask].mean(axis=-1)
            feature_blocks.append(np.log(band_power + 1e-6).astype(np.float32))
    feature_blocks.append(np.log(np.var(x, axis=-1) + 1e-6).astype(np.float32))
    return np.concatenate(feature_blocks, axis=1).astype(np.float32)


@dataclass
class StandardScaler:
    mean_: np.ndarray
    std_: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray):
        mean = x.mean(axis=0, keepdims=True)
        std = x.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        return cls(mean_=mean.astype(np.float32), std_=std.astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean_) / self.std_).astype(np.float32)
