from __future__ import annotations

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward
from ._temporal_utils import temporal_id_score
from .gram import GRAMMethod


def _logsumexp(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis=axis)


def _safe_std(x: np.ndarray) -> float:
    s = float(np.std(x))
    return s if s > 1e-6 else 1.0


class TemporaMethod(BaseMethod):
    """Pure temporal consistency OOD score."""

    name = "Temp"

    def __init__(
        self,
        temperature: float = 1.0,
        knn_k: int = 10,
        eta: float = 0.5,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 1.0,
        cov_reg: float = 1e-3,
        gram_powers=(1, 2, 3, 4, 5),
        temp_metric: str = "second_order_l2",
        temp_lookback: int = 3,
        temp_reduce: str = "mean",
        temp_cov_reg: float = 1e-3,
    ):
        self.temperature = float(temperature)
        self.knn_k = int(knn_k)
        self.eta = float(eta)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.cov_reg = float(cov_reg)

        self.gram_powers = tuple(gram_powers)
        self.gram = None

        self.temp_metric = str(temp_metric)
        self.temp_lookback = int(temp_lookback)
        self.temp_reduce = str(temp_reduce)
        self.temp_cov_reg = float(temp_cov_reg)

        self.class_means = None
        self.inv_cov = None
        self.nn_index = None
        self.train_features = None

        self.cls_mu = 0.0
        self.cls_std = 1.0
        self.dens_mu = 0.0
        self.dens_std = 1.0
        self.gram_mu = 0.0
        self.gram_std = 1.0
        self.temp_mu = 0.0
        self.temp_std = 1.0

    def _extract_logits_features(self, model, x, device, batch_size):
        logits_t, feats_t = batched_forward(
            model,
            x,
            device,
            batch_size=batch_size,
            return_features=True,
        )
        logits = logits_t.numpy().astype(np.float32)
        feats = feats_t.numpy().astype(np.float32)
        return logits, feats

    def _energy_id(self, logits: np.ndarray) -> np.ndarray:
        scaled = logits / max(self.temperature, 1e-6)
        return self.temperature * _logsumexp(scaled, axis=1)

    def _temp_id(self, features: np.ndarray) -> np.ndarray:
        return temporal_id_score(
            features=features,
            metric=self.temp_metric,
            lookback=self.temp_lookback,
            reduce=self.temp_reduce,
            cov_reg=self.temp_cov_reg,
        )

    def _z(self, x: np.ndarray, mu: float, std: float) -> np.ndarray:
        return (x - mu) / max(std, 1e-6)

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        _, feats = self._extract_logits_features(model, train_x, device, batch_size)
        temp_id = self._temp_id(feats)
        self.temp_mu, self.temp_std = float(temp_id.mean()), _safe_std(temp_id)
        return self

    def predict(self, model, x, device, batch_size=256):
        logits, feats = self._extract_logits_features(model, x, device, batch_size)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = probs.argmax(axis=1)

        temp_id = self._temp_id(feats)
        temp_z = self._z(temp_id, self.temp_mu, self.temp_std)

        id_score = self.gamma * temp_z
        ood_score = (-id_score).astype(np.float32)

        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits,
                "features": feats,
                "id_temp": temp_id.astype(np.float32),
                "id_score": id_score.astype(np.float32),
                "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma, "eta": self.eta},
            },
        )


class TemporaEBOMethod(TemporaMethod):
    """Energy + temporal consistency OOD score."""

    name = "TempEBO"

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        logits, feats = self._extract_logits_features(model, train_x, device, batch_size)
        cls_id = self._energy_id(logits)
        temp_id = self._temp_id(feats)

        self.cls_mu, self.cls_std = float(cls_id.mean()), _safe_std(cls_id)
        self.temp_mu, self.temp_std = float(temp_id.mean()), _safe_std(temp_id)
        return self

    def predict(self, model, x, device, batch_size=256):
        logits, feats = self._extract_logits_features(model, x, device, batch_size)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = probs.argmax(axis=1)

        cls_id = self._energy_id(logits)
        temp_id = self._temp_id(feats)

        cls_z = self._z(cls_id, self.cls_mu, self.cls_std)
        temp_z = self._z(temp_id, self.temp_mu, self.temp_std)

        id_score = self.alpha * cls_z + self.gamma * temp_z
        ood_score = (-id_score).astype(np.float32)

        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits,
                "features": feats,
                "id_cls": cls_id.astype(np.float32),
                "id_temp": temp_id.astype(np.float32),
                "id_score": id_score.astype(np.float32),
                "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma, "eta": self.eta},
            },
        )


class TemporalDensityMethod(TemporaMethod):
    """Energy + density (Mahalanobis/kNN) + temporal consistency OOD score."""

    name = "TempDens"

    def _mahal_id(self, features: np.ndarray) -> np.ndarray:
        diff = features[:, None, :] - self.class_means[None, :, :]
        proj = np.einsum("nkd,dd->nkd", diff, self.inv_cov)
        dists = np.einsum("nkd,nkd->nk", proj, diff)
        return -np.min(dists, axis=1)

    def _knn_id(self, features: np.ndarray, exclude_self: bool = False) -> np.ndarray:
        n_train = self.train_features.shape[0]
        if n_train <= 1:
            return np.zeros(features.shape[0], dtype=np.float32)

        if exclude_self:
            k = min(self.knn_k + 1, n_train)
            dists, _ = self.nn_index.kneighbors(features, n_neighbors=k, return_distance=True)
            d = dists[:, 1:] if dists.shape[1] > 1 else dists
        else:
            k = min(self.knn_k, n_train)
            d, _ = self.nn_index.kneighbors(features, n_neighbors=k, return_distance=True)

        return -d.mean(axis=1).astype(np.float32)

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        labels = np.asarray(train_y, dtype=np.int64)
        logits, feats = self._extract_logits_features(model, train_x, device, batch_size)

        classes = np.unique(labels)
        means = [feats[labels == cls].mean(axis=0) for cls in classes if np.any(labels == cls)]
        if len(means) == 0:
            raise ValueError("TempDens fit failed: empty class feature statistics.")
        self.class_means = np.stack(means, axis=0).astype(np.float32)

        centered = feats - feats.mean(axis=0, keepdims=True)
        cov = np.cov(centered, rowvar=False).astype(np.float32)
        cov = cov + self.cov_reg * np.eye(cov.shape[0], dtype=np.float32)
        self.inv_cov = np.linalg.pinv(cov).astype(np.float32)

        self.train_features = feats.astype(np.float32)
        self.nn_index = NearestNeighbors(n_neighbors=min(max(self.knn_k, 2), feats.shape[0]), metric="euclidean")
        self.nn_index.fit(self.train_features)

        cls_id = self._energy_id(logits)
        mah_id = self._mahal_id(feats)
        knn_id = self._knn_id(feats, exclude_self=True)
        dens_id = self.eta * mah_id + (1.0 - self.eta) * knn_id
        temp_id = self._temp_id(feats)

        self.cls_mu, self.cls_std = float(cls_id.mean()), _safe_std(cls_id)
        self.dens_mu, self.dens_std = float(dens_id.mean()), _safe_std(dens_id)
        self.temp_mu, self.temp_std = float(temp_id.mean()), _safe_std(temp_id)
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.class_means is None or self.inv_cov is None or self.nn_index is None:
            raise ValueError("TempDens must be fitted before predict().")

        logits, feats = self._extract_logits_features(model, x, device, batch_size)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = probs.argmax(axis=1)

        cls_id = self._energy_id(logits)
        mah_id = self._mahal_id(feats)
        knn_id = self._knn_id(feats, exclude_self=False)
        dens_id = self.eta * mah_id + (1.0 - self.eta) * knn_id
        temp_id = self._temp_id(feats)

        cls_z = self._z(cls_id, self.cls_mu, self.cls_std)
        dens_z = self._z(dens_id, self.dens_mu, self.dens_std)
        temp_z = self._z(temp_id, self.temp_mu, self.temp_std)

        id_score = self.alpha * cls_z + self.beta * dens_z + self.gamma * temp_z
        ood_score = (-id_score).astype(np.float32)

        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits,
                "features": feats,
                "id_cls": cls_id.astype(np.float32),
                "id_mah": mah_id.astype(np.float32),
                "id_knn": knn_id.astype(np.float32),
                "id_dens": dens_id.astype(np.float32),
                "id_temp": temp_id.astype(np.float32),
                "id_score": id_score.astype(np.float32),
                "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma, "eta": self.eta},
            },
        )


class TemporalGRAMMethod(TemporaMethod):
    """Energy + GRAM + causal temporal consistency OOD score."""

    name = "TempGRAM"

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        logits, feats = self._extract_logits_features(model, train_x, device, batch_size)
        self.gram = GRAMMethod(powers=self.gram_powers)
        self.gram.fit(model, train_x, train_y, device, batch_size=batch_size)
        gram_out = self.gram.predict(model, train_x, device, batch_size=batch_size)

        cls_id = self._energy_id(logits)
        gram_id = -gram_out.ood_score.astype(np.float32)
        temp_id = self._temp_id(feats)

        self.cls_mu, self.cls_std = float(cls_id.mean()), _safe_std(cls_id)
        self.gram_mu, self.gram_std = float(gram_id.mean()), _safe_std(gram_id)
        self.temp_mu, self.temp_std = float(temp_id.mean()), _safe_std(temp_id)
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.gram is None:
            raise ValueError("TempGRAM must be fitted before predict().")

        logits, feats = self._extract_logits_features(model, x, device, batch_size)
        probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = probs.argmax(axis=1)

        gram_out = self.gram.predict(model, x, device, batch_size=batch_size)
        cls_id = self._energy_id(logits)
        gram_id = -gram_out.ood_score.astype(np.float32)
        temp_id = self._temp_id(feats)

        cls_z = self._z(cls_id, self.cls_mu, self.cls_std)
        gram_z = self._z(gram_id, self.gram_mu, self.gram_std)
        temp_z = self._z(temp_id, self.temp_mu, self.temp_std)

        id_score = self.alpha * cls_z + self.beta * gram_z + self.gamma * temp_z
        ood_score = (-id_score).astype(np.float32)

        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits,
                "features": feats,
                "id_cls": cls_id.astype(np.float32),
                "id_gram": gram_id.astype(np.float32),
                "id_temp": temp_id.astype(np.float32),
                "id_score": id_score.astype(np.float32),
                "gram_ood": gram_out.ood_score.astype(np.float32),
                "weights": {"alpha": self.alpha, "beta": self.beta, "gamma": self.gamma},
            },
        )
