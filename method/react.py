import numpy as np
from scipy.special import logsumexp

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc, linear_logits


class ReActMethod(BaseMethod):
    name = "ReAct"

    def __init__(self, percentile: float = 90.0):
        self.percentile = float(percentile)
        self.threshold = None

    def fit(self, model, train_x, device, batch_size=256, **kwargs):
        _, feats = batched_forward(model, train_x, device, batch_size=batch_size, return_features=True)
        self.threshold = float(np.percentile(feats.numpy().astype(np.float32).ravel(), self.percentile))
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.threshold is None:
            raise ValueError("ReActMethod must be fitted before predict().")

        logits, feats = batched_forward(model, x, device, batch_size=batch_size, return_features=True)
        weight, bias = extract_fc(model)
        clipped_feats = np.clip(feats.numpy().astype(np.float32), a_min=None, a_max=self.threshold)
        clipped_logits = linear_logits(clipped_feats, weight, bias)
        pred = clipped_logits.argmax(axis=1)
        energy = logsumexp(clipped_logits, axis=1)
        ood_score = -energy
        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits.numpy(),
                "features": feats.numpy(),
                "clipped_logits": clipped_logits,
                "energy": energy,
                "threshold": self.threshold,
            },
        )
