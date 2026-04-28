import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc


class GradNormMethod(BaseMethod):
    name = "GradNorm"

    def _gradnorm(
        self,
        features: np.ndarray,
        weight: np.ndarray,
        bias: np.ndarray,
        num_classes: int,
        device: torch.device,
    ) -> np.ndarray:
        fc = torch.nn.Linear(weight.shape[1], weight.shape[0]).to(device=device, dtype=torch.float32)
        fc.weight.data.copy_(torch.from_numpy(weight))
        fc.bias.data.copy_(torch.from_numpy(bias))

        targets = torch.ones((1, num_classes), device=fc.weight.device) / num_classes
        confs = []
        for feat in features:
            fc.zero_grad(set_to_none=True)
            feat_tensor = torch.from_numpy(feat[None]).to(fc.weight.device)
            loss = torch.mean(torch.sum(-targets * F.log_softmax(fc(feat_tensor), dim=-1), dim=-1))
            loss.backward()
            layer_grad_norm = torch.sum(torch.abs(fc.weight.grad.data)).detach().cpu().item()
            confs.append(layer_grad_norm)
        return np.asarray(confs, dtype=np.float32)

    def predict(self, model, x, device, batch_size=256):
        logits, feats = batched_forward(model, x, device, batch_size=batch_size, return_features=True)
        weight, bias = extract_fc(model)
        gradnorm_scores = self._gradnorm(
            feats.numpy().astype(np.float32),
            weight,
            bias,
            logits.shape[1],
            device,
        )
        pred = logits.numpy().argmax(axis=1)
        ood_score = -gradnorm_scores
        return MethodOutput(
            pred=pred,
            ood_score=ood_score,
            extra={"logits": logits.numpy(), "features": feats.numpy(), "gradnorm": gradnorm_scores},
        )
