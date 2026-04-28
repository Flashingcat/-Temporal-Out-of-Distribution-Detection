from __future__ import annotations

from typing import Tuple

import numpy as np
import torch


def batched_forward(
    model,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    return_features: bool = False,
):
    tensor = torch.from_numpy(x.astype(np.float32, copy=False))
    logits_all = []
    feats_all = []
    model.eval()
    with torch.no_grad():
        for start in range(0, tensor.shape[0], batch_size):
            batch = tensor[start:start + batch_size].to(device)
            if return_features:
                logits, feats = model(batch, return_features=True)
                logits_all.append(logits.detach().cpu())
                feats_all.append(feats.detach().cpu())
            else:
                logits = model(batch)
                logits_all.append(logits.detach().cpu())

    logits = torch.cat(logits_all, dim=0)
    if return_features:
        feats = torch.cat(feats_all, dim=0)
        return logits, feats
    return logits


def extract_fc(model) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(model, "classifier") and isinstance(model.classifier, torch.nn.Linear):
        weight = model.classifier.weight.detach().cpu().numpy().astype(np.float32)
        bias = model.classifier.bias.detach().cpu().numpy().astype(np.float32)
        return weight, bias

    if hasattr(model, "classifier_block") and len(model.classifier_block) > 0:
        layer = model.classifier_block[0]
        if isinstance(layer, torch.nn.Linear):
            weight = layer.weight.detach().cpu().numpy().astype(np.float32)
            bias = layer.bias.detach().cpu().numpy().astype(np.float32)
            return weight, bias

    if hasattr(model, "svm_weight") and hasattr(model, "svm_bias"):
        weight = model.svm_weight.detach().cpu().numpy().astype(np.float32)
        bias = model.svm_bias.detach().cpu().numpy().astype(np.float32)
        return weight, bias

    raise ValueError(
        f"Could not locate a final linear classifier on model type {type(model).__name__}."
    )


def linear_logits(features: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return features @ weight.T + bias
