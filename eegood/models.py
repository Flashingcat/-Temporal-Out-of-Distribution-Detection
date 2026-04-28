from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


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


class EEGNetClassifier(nn.Module):

    def __init__(self,
                 num_classes: int,
                 chans: int,
                 samples: int,
                 kernLenght: int,
                 F1: int,
                 D: int,
                 F2: int,
                 dropoutRate:  float,
                 norm_rate: float):
        super(EEGNetClassifier, self).__init__()

        self.n_classes = num_classes
        self.Chans = chans
        self.Samples = samples
        self.kernLenght = kernLenght
        self.F1 = F1
        self.D = D
        self.F2 = F2
        self.dropoutRate = dropoutRate
        self.norm_rate = norm_rate

        self.block1 = nn.Sequential(
            nn.ZeroPad2d((self.kernLenght // 2 - 1,
                          self.kernLenght - self.kernLenght // 2, 0,
                          0)),  # left, right, up, bottom
            nn.Conv2d(in_channels=1,
                      out_channels=self.F1,
                      kernel_size=(1, self.kernLenght),
                      stride=1,
                      bias=False),
            nn.BatchNorm2d(num_features=self.F1),
            # DepthwiseConv2d
            nn.Conv2d(in_channels=self.F1,
                      out_channels=self.F1 * self.D,
                      kernel_size=(self.Chans, 1),
                      groups=self.F1,
                      bias=False),
            nn.BatchNorm2d(num_features=self.F1 * self.D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(p=self.dropoutRate))

        self.block2 = nn.Sequential(
            nn.ZeroPad2d((7, 8, 0, 0)),
            # SeparableConv2d
            nn.Conv2d(in_channels=self.F1 * self.D,
                      out_channels=self.F1 * self.D,
                      kernel_size=(1, 16),
                      stride=1,
                      groups=self.F1 * self.D,
                      bias=False),
            nn.Conv2d(in_channels=self.F1 * self.D,
                      out_channels=self.F2,
                      kernel_size=(1, 1),
                      stride=1,
                      bias=False),
            nn.BatchNorm2d(num_features=self.F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(self.dropoutRate))
        
        self.classifier_block = nn.Sequential(
            nn.Linear(in_features=self.F2 * (self.Samples // (4 * 8)),
                    out_features=self.n_classes,
                    bias=True))


    def forward(self, x: torch.Tensor, return_features: bool = False):
        if x.dim() == 3:
            x = x.unsqueeze(1)   # [B, C, T] -> [B, 1, C, T]

        output = self.block1(x)
        output = self.block2(output)
        features = output.reshape(output.size(0), -1)
        logits = self.classifier_block(features)
        if return_features:
            return logits, features
        return logits


class ShallowConvNetClassifier(nn.Module):
    def __init__(self, num_classes: int, chans: int, samples: int):
        super().__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(1, 65), stride=1, padding="same"),
            nn.BatchNorm2d(32, momentum=0.1, affine=True, eps=1e-5),
            nn.Conv2d(32, 64, kernel_size=(chans, 1), padding="valid", groups=32),
            nn.BatchNorm2d(64, momentum=0.1, affine=True, eps=1e-5),
        )
        self.dropout = nn.Dropout(0.5)
        with torch.no_grad():
            dummy = torch.zeros(1, chans, samples)
            feat_dim = self._forward_features(dummy).shape[1]
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.ELU(),
            nn.Dropout(0.5),
        )
        self.classifier = nn.Linear(256, num_classes)

    def _forward_features(self, x):
        x = self.layer1(x.unsqueeze(1))
        x = torch.square(x)
        x = torch.nn.functional.avg_pool2d(x, (1, 35), (1, 7))
        x = torch.log(torch.clamp(x, min=1e-6))
        x = self.dropout(x)
        return x.flatten(1)

    def forward(self, x, return_features: bool = False):
        features = self.projector(self._forward_features(x))
        logits = self.classifier(features)
        if return_features:
            return logits, features
        return logits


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
