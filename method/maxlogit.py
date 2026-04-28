import numpy as np

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward


class MaxLogitMethod(BaseMethod):
    name = "MaxLogit"

    def predict(self, model, x, device, batch_size=256):
        logits = batched_forward(model, x, device, batch_size=batch_size, return_features=False).numpy()
        pred = logits.argmax(axis=1)
        ood_score = -logits.max(axis=1)
        return MethodOutput(pred=pred, ood_score=ood_score, extra={"logits": logits})
