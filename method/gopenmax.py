import numpy as np
import torch
from scipy.stats import weibull_min
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import BaseMethod, MethodOutput


class GOpenMaxMethod(BaseMethod):
    name = "G-OpenMax"

    def __init__(
        self,
        tail_size=20,
        alpha=2,
        synthetic_ratio=1.0,
        mix_alpha=0.5,
        random_state=42,
    ):
        self.tail_size = tail_size
        self.alpha = alpha
        self.synthetic_ratio = synthetic_ratio
        self.mix_alpha = mix_alpha
        self.random_state = random_state
        self.num_known_classes = None
        self.unknown_class = None
        self.class_means = None
        self.weibull_params = {}
        self.g_classifier = None
        self.selector = None

    def _fit_openmax_stats(self, logits, features, labels):
        labels = np.asarray(labels)
        preds = np.asarray(logits).argmax(axis=1)
        correct_mask = preds == labels
        if correct_mask.sum() >= np.unique(labels).size:
            features = np.asarray(features)[correct_mask]
            labels = labels[correct_mask]
        else:
            features = np.asarray(features)

        num_classes = int(np.asarray(logits).shape[1])
        self.class_means = np.zeros((num_classes, features.shape[1]), dtype=np.float32)
        self.weibull_params = {}
        for cls in range(num_classes):
            cls_mask = labels == cls
            cls_features = features[cls_mask]
            if cls_features.shape[0] == 0:
                continue
            mean_vec = cls_features.mean(axis=0)
            self.class_means[cls] = mean_vec.astype(np.float32)
            distances = np.linalg.norm(cls_features - mean_vec[None, :], axis=1)
            tail = np.sort(distances)[-min(self.tail_size, distances.shape[0]):]
            shape, loc, scale = weibull_min.fit(tail, floc=0)
            if not np.isfinite(scale) or scale < 1e-6:
                scale = 1e-6
            if not np.isfinite(shape) or shape < 1e-6:
                shape = 1.0
            self.weibull_params[cls] = (shape, loc, scale)

    def _generate_synthetic_unknowns(self, features, labels):
        rng = np.random.default_rng(self.random_state)
        labels = np.asarray(labels)
        classes = np.unique(labels)
        n_target = max(int(features.shape[0] * self.synthetic_ratio), len(classes) * 8)
        by_class = {cls: np.flatnonzero(labels == cls) for cls in classes}

        synth = []
        synth_target = []
        max_trials = max(10 * n_target, 100)
        trials = 0

        while len(synth) < n_target and trials < max_trials:
            cls_a, cls_b = rng.choice(classes, size=2, replace=False)
            idx_a = rng.choice(by_class[cls_a])
            idx_b = rng.choice(by_class[cls_b])
            lam = float(rng.beta(self.mix_alpha, self.mix_alpha))
            lam = min(max(lam, 0.2), 0.8)
            mix = lam * features[idx_a] + (1.0 - lam) * features[idx_b]
            synth.append(mix.astype(np.float32))
            synth_target.append(int(cls_a if lam >= 0.5 else cls_b))
            trials += 1

        if not synth:
            return np.empty((0, features.shape[1]), dtype=np.float32), np.empty((0,), dtype=np.int64)
        return np.asarray(synth, dtype=np.float32), np.asarray(synth_target, dtype=np.int64)

    def fit(self, train_logits, train_features, train_labels):
        features = np.asarray(train_features, dtype=np.float32)
        labels = np.asarray(train_labels, dtype=np.int64)
        self.num_known_classes = int(np.unique(labels).size)
        self.unknown_class = self.num_known_classes

        # A closed-set selector plays the role of the paper's pre-trained Net for
        # screening mixed samples that should behave like "unknown".
        self.selector = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                multi_class="auto",
                random_state=self.random_state,
            ),
        )
        self.selector.fit(features, labels)

        synth_x, synth_target = self._generate_synthetic_unknowns(features, labels)
        if synth_x.shape[0] > 0:
            synth_pred = self.selector.predict(synth_x)
            selected_mask = synth_pred != synth_target
            selected_x = synth_x[selected_mask]
        else:
            selected_x = synth_x

        if selected_x.shape[0] == 0:
            selected_x = synth_x
        if selected_x.shape[0] == 0:
            # Conservative fallback so the method still runs on tiny datasets.
            rng = np.random.default_rng(self.random_state)
            noise = rng.normal(loc=0.0, scale=0.05, size=features.shape).astype(np.float32)
            selected_x = features + noise

        g_train_x = np.concatenate([features, selected_x], axis=0)
        g_train_y = np.concatenate(
            [labels, np.full(selected_x.shape[0], self.unknown_class, dtype=np.int64)],
            axis=0,
        )

        self.g_classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=4000,
                multi_class="multinomial",
                class_weight="balanced",
                random_state=self.random_state,
            ),
        )
        self.g_classifier.fit(g_train_x, g_train_y)
        g_logits = self.g_classifier.decision_function(g_train_x).astype(np.float32)
        self._fit_openmax_stats(g_logits, g_train_x, g_train_y)
        return self

    def _openmax_prob(self, logits, features):
        logits = np.asarray(logits, dtype=np.float32)
        features = np.asarray(features, dtype=np.float32)
        num_classes = logits.shape[0]
        ranked = np.argsort(logits)[::-1][: min(self.alpha, num_classes)]
        revised = logits.copy()
        for rank, cls in enumerate(ranked):
            if cls not in self.weibull_params:
                continue
            distance = np.linalg.norm(features - self.class_means[cls])
            shape, loc, scale = self.weibull_params[cls]
            wscore = float(weibull_min.cdf(distance, shape, loc=loc, scale=scale))
            rank_weight = float(self.alpha - rank) / float(self.alpha)
            revised[cls] *= max(0.0, 1.0 - wscore * rank_weight)

        probs = np.exp(revised - revised.max())
        probs /= probs.sum() + 1e-12
        return probs

    def predict(self, model, x, device, batch_size=256):
        feat_list = []
        tensor = torch.from_numpy(x.astype(np.float32))
        model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                _, feats = model(tensor[start:start + batch_size].to(device), return_features=True)
                feat_list.append(feats.cpu().numpy())
        feats = np.concatenate(feat_list, axis=0).astype(np.float32)
        logits = self.g_classifier.decision_function(feats).astype(np.float32)
        if logits.ndim == 1:
            logits = np.stack([-logits, logits], axis=1)

        preds = []
        scores = []
        for logit, feat in zip(logits, feats):
            probs = self._openmax_prob(logit, feat)
            preds.append(int(np.argmax(probs[: self.num_known_classes])))
            scores.append(float(probs[self.unknown_class]))

        return MethodOutput(
            pred=np.asarray(preds),
            ood_score=np.asarray(scores),
            extra={"logits": logits, "features": feats},
        )
