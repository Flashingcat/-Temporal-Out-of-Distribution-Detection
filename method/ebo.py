import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import BaseMethod, MethodOutput


class EBOMethod(BaseMethod):
    name = "EBO"

    def __init__(self):
        self.temperature = 1.0

    def _score(self, model, x, device, batch_size):
        preds = []
        scores = []

        tensor = torch.from_numpy(x.astype(np.float32))
        model.eval()

        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                batch = tensor[start:start + batch_size].to(device)
                logits = model(batch)

                probs = torch.softmax(logits, dim=1)
                batch_preds = probs.argmax(dim=1)

                # Energy 越大越像 ID
                energy = self.temperature * torch.logsumexp(
                    logits / self.temperature, dim=1
                )

                # 统一成越大越像 OOD
                ood_score = -energy

                preds.append(batch_preds.cpu().numpy())
                scores.append(ood_score.cpu().numpy())

        return np.concatenate(preds, axis=0), np.concatenate(scores, axis=0)

    def predict(self, model, x, device, batch_size=256):
        pred, score = self._score(model, x, device, batch_size)
        return MethodOutput(
            pred=pred,
            ood_score=score,
            extra={"batch_size": batch_size},
        )