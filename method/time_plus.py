from __future__ import annotations

import numpy as np
import torch

from .base import BaseMethod, MethodOutput
from ._torch_utils import batched_forward, extract_fc, linear_logits
from .gram import _FeatureExtractor as _GramFeatureExtractor
from .gram import _delta, _gram_power


def _logsumexp(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis=axis)


def _causal_mean(arr: np.ndarray, history: int) -> np.ndarray:
    n = arr.shape[0]
    out = np.empty_like(arr, dtype=np.float32)
    for t in range(n):
        s = max(0, t - history)
        out[t] = arr[s : t + 1].mean(axis=0)
    return out.astype(np.float32)


class TimePlusMethod(BaseMethod):
    """Causal temporal wrapper: aggregate model outputs over current and past windows."""

    def __init__(self, base_method: BaseMethod, history: int = 3):
        self.base_method = base_method
        self.history = int(history)
        self.name = f"time+{base_method.name}"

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

    def _score_from_agg(self, method, model, device, agg_logits, agg_features, agg_gram_logits, agg_gram_layers):
        name = method.name

        if name == "MSP":
            probs = torch.softmax(torch.from_numpy(agg_logits), dim=1).numpy()
            return probs.argmax(axis=1), 1.0 - probs.max(axis=1), {"logits": agg_logits}

        if name == "ODIN":
            t = float(getattr(method, "temperature", 1.0))
            scaled = agg_logits / max(t, 1e-6)
            probs = torch.softmax(torch.from_numpy(scaled), dim=1).numpy()
            return probs.argmax(axis=1), 1.0 - probs.max(axis=1), {"logits": agg_logits, "temperature": t}

        if name == "MaxLogit":
            return agg_logits.argmax(axis=1), -agg_logits.max(axis=1), {"logits": agg_logits}

        if name == "EBO":
            return agg_logits.argmax(axis=1), -_logsumexp(agg_logits, axis=1), {"logits": agg_logits}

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
                        ) / (norm_factor + 1e-6)
            confs = confs + 1e-6
            score = (deviations.squeeze(1) / confs.cpu()).numpy()
            return preds, score, {
                "logits": agg_gram_logits,
                "deviation": deviations.squeeze(1).numpy(),
                "confidence": confs.cpu().numpy(),
            }

        return method.predict, None, {}

    def predict(self, model, x, device, batch_size=256):
        x = np.asarray(x, dtype=np.float32)
        raw_logits, raw_features = self._forward_logits_feats(model, x, device, batch_size)
        agg_logits = _causal_mean(raw_logits, history=self.history)
        agg_features = _causal_mean(raw_features, history=self.history)

        agg_gram_logits = None
        agg_gram_layers = None
        if self.base_method.name == "GRAM":
            gram_logits, gram_layers = self._forward_gram_feats(model, x, device, batch_size)
            agg_gram_logits = _causal_mean(gram_logits, history=self.history)
            agg_gram_layers = [_causal_mean(layer, history=self.history) for layer in gram_layers]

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
            out = self.base_method.predict(model, x, device, batch_size=batch_size)
            # Fallback: preserve baseline behavior but still expose temporal aggregated representations.
            extra = dict(out.extra) if isinstance(out.extra, dict) else {}
            extra.update(
                {
                    "time_plus": True,
                    "base_method": self.base_method.name,
                    "history": self.history,
                    "aggregation_level": "fallback_baseline_predict",
                    "agg_logits": agg_logits.astype(np.float32),
                    "agg_features": agg_features.astype(np.float32),
                }
            )
            return MethodOutput(pred=out.pred, ood_score=out.ood_score.astype(np.float32), extra=extra)

        pred, ood_score, inner_extra = score_result
        extra = dict(inner_extra) if isinstance(inner_extra, dict) else {}
        extra.update(
            {
                "time_plus": True,
                "base_method": self.base_method.name,
                "history": self.history,
                "aggregation_level": "causal_feature_logit_mean",
                "agg_logits": agg_logits.astype(np.float32),
                "agg_features": agg_features.astype(np.float32),
            }
        )
        return MethodOutput(
            pred=np.asarray(pred),
            ood_score=np.asarray(ood_score, dtype=np.float32),
            extra=extra,
        )
