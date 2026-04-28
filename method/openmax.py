import numpy as np
from scipy.stats import weibull_min
import torch

from .base import BaseMethod, MethodOutput


class OpenMaxMethod(BaseMethod):
    name = "OpenMax"

    def __init__(self, tail_size=20, alpha=2):
        self.tail_size = tail_size
        self.alpha = alpha
        self.class_means = None
        self.weibull_params = {}

    def fit(self, train_logits, train_features, train_labels):
        labels = np.asarray(train_labels)
        preds = np.asarray(train_logits).argmax(axis=1)
        correct_mask = preds == labels
        if correct_mask.sum() >= np.unique(labels).size:
            features = np.asarray(train_features)[correct_mask]
            logits = np.asarray(train_logits)[correct_mask]
            labels = labels[correct_mask]
        else:
            features = np.asarray(train_features)
            logits = np.asarray(train_logits)

        num_classes = int(np.asarray(train_logits).shape[1])
        self.class_means = []
        self.weibull_params = {}
        np.set_printoptions(threshold=np.inf)

        for cls in range(num_classes):
            cls_mask = labels == cls
            cls_features = features[cls_mask]
            if cls_features.shape[0] == 0:
                cls_features = np.asarray(train_features)[np.asarray(train_labels) == cls]
            if cls_features.shape[0] == 0:
                raise ValueError(f"No samples for class {cls} when fitting OpenMax.")
            mean_vec = cls_features.mean(axis=0)
            self.class_means.append(mean_vec)
            distances = np.linalg.norm(cls_features - mean_vec[None, :], axis=1)
            tail = np.sort(distances)[-min(self.tail_size, distances.shape[0]):]
            shape, loc, scale = weibull_min.fit(tail, floc=0)
            if not np.isfinite(scale) or scale < 1e-6:
                scale = 1e-6
            if not np.isfinite(shape) or shape < 1e-6:
                shape = 1.0
            self.weibull_params[cls] = (shape, loc, scale)

        self.class_means = np.asarray(self.class_means, dtype=np.float32)
        return self

    def _openmax_prob(self, logits, features):
        logits = np.asarray(logits, dtype=np.float32)
        features = np.asarray(features, dtype=np.float32)
        num_classes = logits.shape[0]
        ranked = np.argsort(logits)[::-1][: min(self.alpha, num_classes)]
        omega = np.zeros(num_classes, dtype=np.float32)
        for rank, cls in enumerate(ranked):
            omega[cls] = float(self.alpha - rank) / float(self.alpha)

        revised = logits.copy()
        unknown = 0.0
        for cls in range(num_classes):
            distance = np.linalg.norm(features - self.class_means[cls])
            shape, loc, scale = self.weibull_params[cls]
            wscore = float(weibull_min.cdf(distance, shape, loc=loc, scale=scale))
            delta = revised[cls] * wscore * omega[cls]
            revised[cls] -= delta
            unknown += delta

        known_exp = np.exp(revised - revised.max())
        unknown_exp = np.exp(unknown)
        denom = known_exp.sum() + unknown_exp
        known_prob = known_exp / denom
        unknown_prob = unknown_exp / denom
        return known_prob, float(unknown_prob)

    def predict(self, train_model, x, device, batch_size=256):
        logits_all = []
        feats_all = []
        tensor = torch.from_numpy(x.astype(np.float32))
        train_model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                logits, feats = train_model(tensor[start:start + batch_size].to(device), return_features=True)
                logits_all.append(logits.cpu().numpy())
                feats_all.append(feats.cpu().numpy())
        logits = np.concatenate(logits_all, axis=0)
        feats = np.concatenate(feats_all, axis=0)

        preds = []
        scores = []
        for logit, feat in zip(logits, feats):
            known_prob, unknown_prob = self._openmax_prob(logit, feat)
            preds.append(int(np.argmax(known_prob)))
            scores.append(float(unknown_prob))

        return MethodOutput(pred=np.asarray(preds), ood_score=np.asarray(scores), extra={"logits": logits, "features": feats})
