import numpy as np
from scipy.special import logsumexp

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc, linear_logits


class DICEMethod(BaseMethod):
    name = "DICE"

    def __init__(self, p: float = 90.0):
        self.p = float(p)
        self.mean_act = None
        self.masked_w = None
        self.threshold = None

    def fit(self, model, train_x, device, batch_size=256, **kwargs):
        _, feats = batched_forward(model, train_x, device, batch_size=batch_size, return_features=True)
        self.mean_act = feats.numpy().astype(np.float32).mean(axis=0)
        weight, _ = extract_fc(model)
        contrib = self.mean_act[None, :] * weight
        self.threshold = float(np.percentile(contrib, self.p))
        self.masked_w = weight * (contrib > self.threshold).astype(np.float32)
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.masked_w is None:
            raise ValueError("DICEMethod must be fitted before predict().")

        logits, feats = batched_forward(model, x, device, batch_size=batch_size, return_features=True)
        _, bias = extract_fc(model)
        masked_logits = linear_logits(feats.numpy().astype(np.float32), self.masked_w, bias)
        pred = masked_logits.argmax(axis=1)
        energy = logsumexp(masked_logits, axis=1)
        ood_score = -energy
        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={
                "logits": logits.numpy(),
                "features": feats.numpy(),
                "masked_logits": masked_logits,
                "energy": energy,
                "threshold": self.threshold,
            },
        )
