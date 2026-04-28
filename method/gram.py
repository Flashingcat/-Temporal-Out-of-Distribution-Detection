from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .base import BaseMethod, MethodOutput


def _gram_power(feature: torch.Tensor, power: int) -> torch.Tensor:
    temp = feature.detach() ** power
    temp = temp.reshape(temp.shape[0], temp.shape[1], -1)
    temp = torch.matmul(temp, temp.transpose(2, 1)).sum(dim=2)
    temp = (temp.sign() * torch.abs(temp) ** (1.0 / power)).reshape(temp.shape[0], -1)
    return temp


def _delta(mins: torch.Tensor, maxs: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    dev = (F.relu(mins - x) / torch.abs(mins + 1e-6)).sum(dim=1, keepdim=True)
    dev += (F.relu(x - maxs) / torch.abs(maxs + 1e-6)).sum(dim=1, keepdim=True)
    return dev


class _FeatureExtractor(torch.nn.Module):
    def __init__(self, torch_model):
        super().__init__()
        self.torch_model = torch_model
        self.feat_list = []

        def hook_fn(_, __, output):
            self.feat_list.append(output)

        hooked_layers = []
        for layer in torch_model.modules():
            if isinstance(layer, (torch.nn.Conv2d, torch.nn.ReLU, torch.nn.ELU)):
                hooked_layers.append(layer)
        self.hooks = [layer.register_forward_hook(hook_fn) for layer in hooked_layers]

    def forward(self, x):
        logits = self.torch_model(x)
        feats = self.feat_list.copy()
        self.feat_list.clear()
        return logits, feats

    def close(self):
        for hook in self.hooks:
            hook.remove()


class GRAMMethod(BaseMethod):
    name = "GRAM"

    def __init__(self, powers=(1, 2, 3, 4, 5)):
        self.powers = tuple(int(p) for p in powers)
        self.feature_min = None
        self.feature_max = None
        self.normalize_factors = None

    def fit(self, model, train_x, train_y, device, batch_size=256, **kwargs):
        labels = np.asarray(train_y, dtype=np.int64)
        num_classes = int(labels.max()) + 1
        extractor = _FeatureExtractor(model)
        tensor = torch.from_numpy(train_x.astype(np.float32, copy=False))

        gram_features = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: None)))
        mins = {}
        maxs = {}
        class_counts = Counter(labels.tolist())

        model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                batch = tensor[start:start + batch_size].to(device)
                batch_y = torch.from_numpy(labels[start:start + batch_size])
                _, feature_list = extractor(batch)
                for layer_idx, feature in enumerate(feature_list):
                    for power in self.powers:
                        gram_feature = _gram_power(feature, power).cpu()
                        for cls in range(num_classes):
                            cls_mask = batch_y == cls
                            if not torch.any(cls_mask):
                                continue
                            selected = gram_feature[cls_mask]
                            if gram_features[layer_idx][power][cls] is None:
                                gram_features[layer_idx][power][cls] = selected
                            else:
                                gram_features[layer_idx][power][cls] = torch.cat(
                                    [gram_features[layer_idx][power][cls], selected], dim=0
                                )

        normalize_factors = []
        for layer_idx in gram_features:
            total_delta = None
            for cls in class_counts:
                feats = gram_features[layer_idx][self.powers[0]][cls]
                count = feats.shape[0]
                split = max(1, int(0.1 * count))
                val_idx = np.arange(count)[:split]
                train_idx = np.arange(count)[split:]
                if train_idx.size == 0:
                    train_idx = val_idx
                class_deltas = 0
                for power in self.powers:
                    cls_feats = gram_features[layer_idx][power][cls]
                    mins[layer_idx, power, cls] = cls_feats[train_idx].min(dim=0, keepdim=True)[0]
                    maxs[layer_idx, power, cls] = cls_feats[train_idx].max(dim=0, keepdim=True)[0]
                    class_deltas += _delta(
                        mins[layer_idx, power, cls],
                        maxs[layer_idx, power, cls],
                        cls_feats[val_idx],
                    )
                total_delta = class_deltas if total_delta is None else torch.cat([total_delta, class_deltas], dim=0)
            normalize_factors.append(total_delta.mean(dim=0, keepdim=True))

        self.feature_min = mins
        self.feature_max = maxs
        self.normalize_factors = torch.cat(normalize_factors, dim=1)
        extractor.close()
        return self

    def predict(self, model, x, device, batch_size=256):
        if self.normalize_factors is None:
            raise ValueError("GRAMMethod must be fitted before predict().")

        extractor = _FeatureExtractor(model)
        tensor = torch.from_numpy(x.astype(np.float32, copy=False))
        pred_list = []
        score_list = []
        logits_list = []
        deviation_list = []
        conf_list = []

        model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                batch = tensor[start:start + batch_size].to(device)
                logits, feature_list = extractor(batch)
                probs = torch.softmax(logits, dim=1)
                confs, preds = probs.max(dim=1)
                deviations = torch.zeros((logits.shape[0], 1), dtype=torch.float32)

                for layer_idx, feature in enumerate(feature_list):
                    norm_factor = self.normalize_factors[:, layer_idx].item()
                    for power in self.powers:
                        gram_feature = _gram_power(feature, power).cpu()
                        for cls in range(logits.shape[1]):
                            cls_mask = preds.cpu() == cls
                            if not torch.any(cls_mask):
                                continue
                            deviations[cls_mask] += _delta(
                                self.feature_min[layer_idx, power, cls],
                                self.feature_max[layer_idx, power, cls],
                                gram_feature[cls_mask],
                            ) / (norm_factor + 1e-6)

                confs_cpu = confs.cpu() + 1e-6
                openood_score = (deviations.squeeze(1) / confs_cpu).numpy()
                pred_list.append(preds.cpu().numpy())
                score_list.append(openood_score)
                logits_list.append(logits.cpu().numpy())
                deviation_list.append(deviations.squeeze(1).numpy())
                conf_list.append(confs.cpu().numpy())

        extractor.close()
        return MethodOutput(
            pred=np.concatenate(pred_list, axis=0),
            ood_score=np.concatenate(score_list, axis=0),
            extra={
                "logits": np.concatenate(logits_list, axis=0),
                "deviation": np.concatenate(deviation_list, axis=0),
                "confidence": np.concatenate(conf_list, axis=0),
            },
        )
