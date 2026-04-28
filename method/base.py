from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class MethodOutput:
    pred: np.ndarray
    ood_score: np.ndarray
    extra: Dict


class BaseMethod:
    name = "base"

    def fit(self, **kwargs):
        return self

    def predict(self, **kwargs) -> MethodOutput:
        raise NotImplementedError
