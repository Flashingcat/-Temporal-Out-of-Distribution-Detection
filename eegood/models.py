from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from eegood.classifiers import (
    ConformerClassifier,
    DeepCNNClassifier,
    DeformerClassifier,
    EEGNetClassifier,
    ShallowConvNetClassifier,
)


@dataclass
class WindowStandardizer:
    mean_: np.ndarray
    std_: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray):
        x32 = x.astype(np.float32)
        mean = x32.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        std = x32.std(axis=(0, 2), keepdims=True).astype(np.float32)
        std[std < 1e-6] = 1.0
        return cls(mean_=mean, std_=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((x.astype(np.float32) - self.mean_) / self.std_).astype(np.float32)


@dataclass
class TrainResult:
    model: nn.Module
    best_val_score: float


def build_model(
    model_name: str,
    num_classes: int,
    chans: int,
    samples: int,
    device: torch.device,
) -> nn.Module:
    F1, D, F2 = 8, 2, 16
    if model_name == "eegnet":
        return EEGNetClassifier(
            num_classes=num_classes,
            chans=chans,
            samples=samples,
            kernLenght=int(samples // 2),
            F1=F1,
            D=D,
            F2=F2,
            dropoutRate=0.5,
            norm_rate=0.25,
        ).to(device)
    if model_name == "shallowconvnet":
        return ShallowConvNetClassifier(num_classes, chans, samples).to(device)
    if model_name in {"deepcnn", "deepconvnet"}:
        return DeepCNNClassifier(num_classes, chans, samples).to(device)
    if model_name == "conformer":
        return ConformerClassifier(num_classes, chans, samples).to(device)
    if model_name == "deformer":
        return DeformerClassifier(num_classes, chans, samples).to(device)
    raise ValueError(f"Unsupported model {model_name}")


def _balanced_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    classes = labels.unique()
    scores = []
    for cls in classes:
        mask = labels == cls
        if mask.any():
            scores.append((preds[mask] == labels[mask]).float().mean().item())
    return float(np.mean(scores)) if scores else 0.0


def evaluate_balanced_accuracy_batched(model, x, y, batch_size, device):
    model.eval()
    logits_all = []
    targets = []

    loader = DataLoader(
        TensorDataset(
            torch.from_numpy(x).float(),
            torch.from_numpy(y).long(),
        ),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            logits = model(batch_x).cpu()

            logits_all.append(logits)
            targets.append(batch_y)

    logits_all = torch.cat(logits_all, dim=0)  
    targets = torch.cat(targets, dim=0)       
    return _balanced_accuracy(logits_all, targets)


def train_model(
    model_name: str,
    train_x: np.ndarray,
    train_y: np.ndarray,
    num_classes: int,
    chans: int,
    samples: int,
    batch_size: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    seed: int,
) -> TrainResult:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        chans=chans,
        samples=samples,
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    class_counts = np.bincount(train_y, minlength=num_classes).astype(np.float32)
    class_counts[class_counts == 0] = 1.0
    # print(class_counts)
    weights = class_counts.sum() / (class_counts * num_classes)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_x.astype(np.float32)),
            torch.from_numpy(train_y.astype(np.int64)),
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )

    best_state = None
    best_score = -1.0
    # patience = 100
    stale_epochs = 0

    for epoch in tqdm(range(epochs)):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
        
        model.eval()
        train_score = evaluate_balanced_accuracy_batched(
            model, train_x, train_y, batch_size=batch_size, device=device
        )

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train score: {train_score:.4f}"
        )
        #     val_logits = model(val_x_tensor)
        #     score = _balanced_accuracy(val_logits, val_y_tensor)
        # if score > best_score:
        #     best_score = score
        #     best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        #     stale_epochs = 0
        # else:
        #     stale_epochs += 1
        #     if stale_epochs >= patience:
        #         break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    torch.cuda.empty_cache()
    return TrainResult(model=model, best_val_score=best_score)
