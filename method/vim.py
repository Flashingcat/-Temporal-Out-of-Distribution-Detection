import numpy as np
from numpy.linalg import norm, pinv
from scipy.special import logsumexp
from sklearn.covariance import EmpiricalCovariance

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc, linear_logits


class VIMMethod(BaseMethod):
    name = "VIM"

    def __init__(self, dim: int = 256):
        self.dim = int(dim)
        self.weight = None
        self.bias = None
        self.u = None
        self.NS = None
        self.alpha = None

    def fit(self, model, train_x, device, batch_size=256, **kwargs):
        _, feats = batched_forward(model, train_x, device, batch_size=batch_size, return_features=True)
        features = feats.numpy().astype(np.float32)
        self.weight, self.bias = extract_fc(model)
        logits = linear_logits(features, self.weight, self.bias)

        self.u = -np.matmul(pinv(self.weight), self.bias)
        ec = EmpiricalCovariance(assume_centered=True)
        ec.fit(features - self.u)
        eig_vals, eigen_vectors = np.linalg.eig(ec.covariance_)

        dim = min(self.dim, max(0, eigen_vectors.shape[1] - 1))
        self.NS = np.ascontiguousarray((eigen_vectors.T[np.argsort(eig_vals * -1)[dim:]]).T)
        vlogit = norm(np.matmul(features - self.u, self.NS), axis=-1)
        self.alpha = float(logits.max(axis=-1).mean() / (vlogit.mean() + 1e-12))
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.NS is None:
            raise ValueError("VIMMethod must be fitted before predict().")

        logits, feats = batched_forward(model, x, device, batch_size=batch_size, return_features=True)
        features = feats.numpy().astype(np.float32)
        linear_out = linear_logits(features, self.weight, self.bias)
        pred = linear_out.argmax(axis=1)
        energy = logsumexp(linear_out, axis=-1)
        vlogit = norm(np.matmul(features - self.u, self.NS), axis=-1) * self.alpha
        ood_score = vlogit - energy
        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits.numpy(),
                "features": features,
                "energy": energy,
                "vlogit": vlogit,
                "alpha": self.alpha,
            },
        )
