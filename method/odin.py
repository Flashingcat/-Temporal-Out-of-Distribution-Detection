import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .base import BaseMethod, MethodOutput


class ODINMethod(BaseMethod):
    name = "ODIN"

    def __init__(self, temperatures=(1.0, 10.0, 100.0, 1000.0), epsilons=(0.0, 0.001, 0.005, 0.01, 0.02, 0.05)):
        self.temperatures = temperatures
        self.epsilons = epsilons
        self.temperature = 10.0
        self.epsilon = 0.005

    def _score(self, model, x, device, batch_size):
        scores = []
        preds = []
        criterion = torch.nn.CrossEntropyLoss()
        tensor = torch.from_numpy(x.astype(np.float32))
        model.eval()

        for start in range(0, tensor.shape[0], batch_size):
            batch = tensor[start:start + batch_size].to(device).clone().detach()
            batch.requires_grad_(True)
            logits = model(batch) / self.temperature
            labels = logits.detach().argmax(dim=1)
            loss = criterion(logits, labels)
            model.zero_grad(set_to_none=True)
            loss.backward()
            grad = batch.grad.detach().sign()
            perturbed = batch - self.epsilon * grad
            logits = model(perturbed) / self.temperature
            probs = torch.softmax(logits, dim=1)
            batch_scores, batch_preds = probs.max(dim=1)
            scores.append((1.0 - batch_scores).detach().cpu().numpy())
            preds.append(batch_preds.detach().cpu().numpy())

        return np.concatenate(preds, axis=0), np.concatenate(scores, axis=0)

    def predict(self, model, x, device, batch_size=256):
        pred, score = self._score(model, x, device, batch_size)
        return MethodOutput(pred=pred, ood_score=score, extra={"temperature": self.temperature, "epsilon": self.epsilon})
