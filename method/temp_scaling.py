import numpy as np
import torch
from torch import nn, optim

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward


class TempScalingMethod(BaseMethod):
    name = "TempScaling"

    def __init__(self, init_temperature: float = 1.5, lr: float = 0.01, max_iter: int = 50):
        self.init_temperature = float(init_temperature)
        self.lr = float(lr)
        self.max_iter = int(max_iter)
        self.temperature = float(init_temperature)

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        logits = batched_forward(model, train_x, device, batch_size=batch_size)
        labels = torch.from_numpy(np.asarray(train_y, dtype=np.int64)).to(device)
        logits = logits.to(device)

        criterion = nn.CrossEntropyLoss()
        temperature = nn.Parameter(
            torch.tensor([self.init_temperature], dtype=torch.float32, device=device)
        )
        optimizer = optim.LBFGS([temperature], lr=self.lr, max_iter=self.max_iter)

        def closure():
            optimizer.zero_grad()
            t = torch.clamp(temperature, min=1e-6)
            loss = criterion(logits / t, labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.temperature = float(torch.clamp(temperature.detach(), min=1e-6).item())
        return self

    def predict(self, model, x, device, batch_size=256):
        logits = batched_forward(model, x, device, batch_size=batch_size)
        scaled_logits = logits / self.temperature
        probs = torch.softmax(scaled_logits, dim=1)
        conf, pred = probs.max(dim=1)
        ood_score = 1.0 - conf
        return MethodOutput(
            pred=pred.cpu().numpy(),
            ood_score=ood_score.cpu().numpy(),
            extra={"temperature": self.temperature},
        )
