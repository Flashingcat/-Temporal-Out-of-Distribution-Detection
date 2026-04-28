import numpy as np
import torch

from .base import BaseMethod, MethodOutput


class MSPMethod(BaseMethod):
    name = "MSP"

    def predict(self, model, x, device, batch_size=256):
        logits_all = []
        tensor = torch.from_numpy(x.astype(np.float32))
        model.eval()
        with torch.no_grad():
            for start in range(0, tensor.shape[0], batch_size):
                logits = model(tensor[start:start + batch_size].to(device))
                logits_all.append(logits.cpu())
        logits = torch.cat(logits_all, dim=0)
        probs = torch.softmax(logits, dim=1).numpy()
        # for i in range(0, logits.shape[0]):
        #     print(labels[i],logits[i],probs[i])
        pred = probs.argmax(axis=1)
        score = 1.0 - probs.max(axis=1)
        return MethodOutput(pred=pred, ood_score=score, extra={"logits": logits.numpy()})
