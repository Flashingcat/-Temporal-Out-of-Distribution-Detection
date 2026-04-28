from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc, linear_logits
from .gram import _FeatureExtractor as _GramFeatureExtractor
from .gram import _delta, _gram_power


def _logsumexp(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis=axis)


class AugPlusMethod(BaseMethod):
    """Prediction-only TTA wrapper: aggregate logits/features after model forwards."""

    def __init__(
        self,
        base_method: BaseMethod,
        num_views: int = 8,
        augmentations: Sequence[str] = (
            "jitter",
            "scaling",
            "time_shift",
            "channel_dropout",
            "time_mask",
        ),
        jitter_std: float = 0.01,
        scale_min: float = 0.9,
        scale_max: float = 1.1,
        max_time_shift_ratio: float = 0.1,
        channel_dropout_prob: float = 0.1,
        time_mask_ratio: float = 0.1,
        seed: int = 42,
    ):
        self.base_method = base_method
        self.name = f"aug+{base_method.name}"

        self.num_views = int(num_views)
        self.augmentations = tuple(augmentations)
        self.jitter_std = float(jitter_std)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.max_time_shift_ratio = float(max_time_shift_ratio)
        self.channel_dropout_prob = float(channel_dropout_prob)
        self.time_mask_ratio = float(time_mask_ratio)
        self.rng = np.random.default_rng(seed)

    def _build_aug_sequence(self) -> List[str]:
        if self.num_views <= 0:
            return []
        aug_pool = list(self.augmentations)
        if len(aug_pool) == 0:
            raise ValueError("augmentations must contain at least one augmentation name.")
        if self.num_views <= len(aug_pool):
            idx = self.rng.permutation(len(aug_pool))[: self.num_views]
            return [aug_pool[i] for i in idx]
        seq = aug_pool.copy()
        while len(seq) < self.num_views:
            seq.append(aug_pool[int(self.rng.integers(0, len(aug_pool)))])
        return seq

    def _augment_batch(self, x: np.ndarray, aug_name: str) -> np.ndarray:
        arr = x.astype(np.float32, copy=True)
        n, c, t = arr.shape
        if aug_name == "jitter":
            arr += self.rng.normal(0.0, self.jitter_std, size=arr.shape).astype(np.float32)
        elif aug_name == "scaling":
            arr *= self.rng.uniform(self.scale_min, self.scale_max, size=(n, 1, 1)).astype(np.float32)
        elif aug_name == "time_shift":
            max_shift = int(round(t * self.max_time_shift_ratio))
            if max_shift > 0:
                shifts = self.rng.integers(-max_shift, max_shift + 1, size=n)
                for i in range(n):
                    arr[i] = np.roll(arr[i], int(shifts[i]), axis=1)
        elif aug_name == "channel_dropout":
            drop_mask = self.rng.random((n, c)) < self.channel_dropout_prob
            for i in range(n):
                arr[i, drop_mask[i]] = 0.0
        elif aug_name == "time_mask":
            mask_len = int(round(t * self.time_mask_ratio))
            if mask_len > 0:
                starts = self.rng.integers(0, max(1, t - mask_len + 1), size=n)
                for i in range(n):
                    s = int(starts[i])
                    arr[i, :, s : s + mask_len] = 0.0
        else:
            raise ValueError(f"Unsupported augmentation name: {aug_name}")
        return arr

    def transform_x(self, x: np.ndarray) -> np.ndarray:
        # Keep fit-phase unchanged: caller should not use this for training now.
        return np.asarray(x, dtype=np.float32)

    def _forward_logits_feats(self, model, x, device, batch_size):
        logits_t, feats_t = batched_forward(model, x, device, batch_size=batch_size, return_features=True)
        return logits_t.numpy().astype(np.float32), feats_t.numpy().astype(np.float32)

    def _forward_gram_feats(self, model, x, device, batch_size):
        extractor = _GramFeatureExtractor(model)
        tensor = torch.from_numpy(x.astype(np.float32, copy=False))
        logits_chunks = []
        layer_chunks = None
        model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                batch = tensor[start : start + batch_size].to(device)
                logits, feature_list = extractor(batch)
                logits_chunks.append(logits.cpu().numpy().astype(np.float32))
                if layer_chunks is None:
                    layer_chunks = [[] for _ in range(len(feature_list))]
                for idx, feat in enumerate(feature_list):
                    layer_chunks[idx].append(feat.detach().cpu().numpy().astype(np.float32))
        extractor.close()
        logits = np.concatenate(logits_chunks, axis=0)
        all_layers = [np.concatenate(chunks, axis=0) for chunks in (layer_chunks or [])]
        return logits, all_layers

    def _aggregate_views(self, model, x, device, batch_size):
        x = np.asarray(x, dtype=np.float32)
        aug_sequence = self._build_aug_sequence()
        views = [x] + [self._augment_batch(x, a) for a in aug_sequence]

        logits_views = []
        feats_views = []
        gram_logits_views = []
        gram_layer_views = None
        need_gram_layers = self.base_method.name == "GRAM"

        for view_x in views:
            logits, feats = self._forward_logits_feats(model, view_x, device, batch_size)
            logits_views.append(logits)
            feats_views.append(feats)
            if need_gram_layers:
                gram_logits, gram_layers = self._forward_gram_feats(model, view_x, device, batch_size)
                gram_logits_views.append(gram_logits)
                if gram_layer_views is None:
                    gram_layer_views = [[] for _ in range(len(gram_layers))]
                for idx, layer in enumerate(gram_layers):
                    gram_layer_views[idx].append(layer)

        agg_logits = np.stack(logits_views, axis=0).mean(axis=0).astype(np.float32)
        agg_features = np.stack(feats_views, axis=0).mean(axis=0).astype(np.float32)
        agg_gram_logits = None
        agg_gram_layers = None
        if need_gram_layers:
            agg_gram_logits = np.stack(gram_logits_views, axis=0).mean(axis=0).astype(np.float32)
            agg_gram_layers = [np.stack(v, axis=0).mean(axis=0).astype(np.float32) for v in gram_layer_views]

        return aug_sequence, agg_logits, agg_features, agg_gram_logits, agg_gram_layers

    def _score_from_agg(self, method, model, device, agg_logits, agg_features, agg_gram_logits, agg_gram_layers):
        name = method.name

        if name == "MSP":
            probs = torch.softmax(torch.from_numpy(agg_logits), dim=1).numpy()
            return probs.argmax(axis=1), 1.0 - probs.max(axis=1), {"logits": agg_logits}

        if name == "MaxLogit":
            return agg_logits.argmax(axis=1), -agg_logits.max(axis=1), {"logits": agg_logits}

        if name == "EBO":
            return agg_logits.argmax(axis=1), -_logsumexp(agg_logits, axis=1), {"logits": agg_logits}

        if name == "TempScaling":
            scaled = agg_logits / float(method.temperature)
            probs = torch.softmax(torch.from_numpy(scaled), dim=1).numpy()
            return probs.argmax(axis=1), 1.0 - probs.max(axis=1), {"logits": agg_logits, "temperature": method.temperature}

        if name == "OpenMax":
            preds = []
            scores = []
            for logit, feat in zip(agg_logits, agg_features):
                known_prob, unknown_prob = method._openmax_prob(logit, feat)
                preds.append(int(np.argmax(known_prob)))
                scores.append(float(unknown_prob))
            return np.asarray(preds), np.asarray(scores, dtype=np.float32), {"logits": agg_logits, "features": agg_features}

        if name == "G-OpenMax":
            logits = method.g_classifier.decision_function(agg_features).astype(np.float32)
            if logits.ndim == 1:
                logits = np.stack([-logits, logits], axis=1)
            preds = []
            scores = []
            for logit, feat in zip(logits, agg_features):
                probs = method._openmax_prob(logit, feat)
                preds.append(int(np.argmax(probs[: method.num_known_classes])))
                scores.append(float(probs[method.unknown_class]))
            return np.asarray(preds), np.asarray(scores, dtype=np.float32), {"logits": logits, "features": agg_features}

        if name == "DICE":
            _, bias = extract_fc(model)
            masked_logits = linear_logits(agg_features, method.masked_w, bias)
            energy = _logsumexp(masked_logits, axis=1)
            return masked_logits.argmax(axis=1), -energy, {"logits": agg_logits, "features": agg_features, "masked_logits": masked_logits}

        if name == "ReAct":
            weight, bias = extract_fc(model)
            clipped_feats = np.clip(agg_features, a_min=None, a_max=method.threshold)
            clipped_logits = linear_logits(clipped_feats, weight, bias)
            energy = _logsumexp(clipped_logits, axis=1)
            return clipped_logits.argmax(axis=1), -energy, {"logits": agg_logits, "features": agg_features, "clipped_logits": clipped_logits}

        if name == "VIM":
            linear_out = linear_logits(agg_features, method.weight, method.bias)
            pred = linear_out.argmax(axis=1)
            energy = _logsumexp(linear_out, axis=1)
            vlogit = np.linalg.norm(np.matmul(agg_features - method.u, method.NS), axis=-1) * method.alpha
            return pred, vlogit - energy, {"logits": agg_logits, "features": agg_features, "energy": energy, "vlogit": vlogit}

        if name == "GradNorm":
            weight, bias = extract_fc(model)
            gradnorm_scores = method._gradnorm(agg_features, weight, bias, agg_logits.shape[1], device)
            return agg_logits.argmax(axis=1), -gradnorm_scores, {"logits": agg_logits, "features": agg_features, "gradnorm": gradnorm_scores}

        if name == "GRAM":
            probs = torch.softmax(torch.from_numpy(agg_gram_logits), dim=1)
            confs, preds_t = probs.max(dim=1)
            preds = preds_t.cpu().numpy()
            deviations = torch.zeros((agg_gram_logits.shape[0], 1), dtype=torch.float32)
            for layer_idx, feature_np in enumerate(agg_gram_layers):
                feature = torch.from_numpy(feature_np)
                norm_factor = method.normalize_factors[:, layer_idx].item()
                for power in method.powers:
                    gram_feature = _gram_power(feature, power).cpu()
                    for cls in range(agg_gram_logits.shape[1]):
                        cls_mask = preds_t.cpu() == cls
                        if not torch.any(cls_mask):
                            continue
                        deviations[cls_mask] += _delta(
                            method.feature_min[layer_idx, power, cls],
                            method.feature_max[layer_idx, power, cls],
                            gram_feature[cls_mask],
                        ) / (norm_factor+1e-6)
            confs = confs+1e-6
            score = (deviations.squeeze(1) / confs.cpu()).numpy()
            return preds, score, {"logits": agg_gram_logits, "deviation": deviations.squeeze(1).numpy(), "confidence": confs.cpu().numpy()}

        if name == "TempDens":
            probs = torch.softmax(torch.from_numpy(agg_logits), dim=1).numpy()
            pred = probs.argmax(axis=1)
            cls_id = method._energy_id(agg_logits)
            mah_id = method._mahal_id(agg_features)
            knn_id = method._knn_id(agg_features, exclude_self=False)
            dens_id = method.eta * mah_id + (1.0 - method.eta) * knn_id
            temp_id = method._temp_id(agg_features)
            cls_z = method._z(cls_id, method.cls_mu, method.cls_std)
            dens_z = method._z(dens_id, method.dens_mu, method.dens_std)
            temp_z = method._z(temp_id, method.temp_mu, method.temp_std)
            id_score = method.alpha * cls_z + method.beta * dens_z + method.gamma * temp_z
            ood_score = -id_score
            return pred, ood_score, {
                "logits": agg_logits,
                "features": agg_features,
                "id_cls": cls_id.astype(np.float32),
                "id_mah": mah_id.astype(np.float32),
                "id_knn": knn_id.astype(np.float32),
                "id_dens": dens_id.astype(np.float32),
                "id_temp": temp_id.astype(np.float32),
                "id_score": id_score.astype(np.float32),
            }

        return method.predict, None, {}

    def predict(self, model, x, device, batch_size=256):
        aug_sequence, agg_logits, agg_features, agg_gram_logits, agg_gram_layers = self._aggregate_views(
            model, x, device, batch_size
        )

        score_result = self._score_from_agg(
            self.base_method,
            model,
            device,
            agg_logits,
            agg_features,
            agg_gram_logits,
            agg_gram_layers,
        )

        if callable(score_result[0]):
            # Unsupported exact aggregation mode for this method; use view-score average fallback.
            views = [np.asarray(x, dtype=np.float32)] + [self._augment_batch(np.asarray(x, dtype=np.float32), a) for a in aug_sequence]
            preds = []
            scores = []
            for view_x in views:
                out = self.base_method.predict(model, view_x, device, batch_size=batch_size)
                preds.append(out.pred.astype(np.int64))
                scores.append(out.ood_score.astype(np.float32))
            scores_arr = np.stack(scores, axis=0).mean(axis=0)
            pred_arr = np.stack(preds, axis=0)
            pred = np.apply_along_axis(lambda r: np.bincount(r).argmax(), 0, pred_arr).astype(np.int64)
            extra = {
                "aug_plus": True,
                "base_method": self.base_method.name,
                "num_views": self.num_views,
                "aug_sequence": aug_sequence,
                "aggregation_level": "view_score_mean_fallback",
            }
            return MethodOutput(pred=pred, ood_score=scores_arr, extra=extra)

        pred, ood_score, inner_extra = score_result
        extra = dict(inner_extra) if isinstance(inner_extra, dict) else {}
        extra.update(
            {
                "aug_plus": True,
                "base_method": self.base_method.name,
                "num_views": self.num_views,
                "aug_sequence": aug_sequence,
                "aggregation_level": "feature_logit_mean",
                "agg_logits": agg_logits.astype(np.float32),
                "agg_features": agg_features.astype(np.float32),
            }
        )
        return MethodOutput(
            pred=np.asarray(pred),
            ood_score=np.asarray(ood_score, dtype=np.float32),
            extra=extra,
        )
