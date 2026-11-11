import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.model import GestureTransformer
from melchior.preprocessing import normalize_sequence

rng = np.random.default_rng(0)
torch.manual_seed(0)
BASE = rng.uniform(100, 200, (21, 2)).astype(np.float32)  # una "mano" fija


def falso(clase):
    seq = np.repeat(BASE[None], 30, 0) + rng.normal(0, 0.5, (30, 21, 2))
    t = np.linspace(0, 60, 30, dtype=np.float32)[:, None]
    if clase == 1:
        seq[:, :, 0] += t   # se mueve a la derecha
    if clase == 2:
        seq[:, :, 1] += t   # baja
    return normalize_sequence(seq)


def dataset(n_por_clase):
    etiquetas = [0, 1, 2] * n_por_clase
    X = torch.tensor(np.stack([falso(c) for c in etiquetas]))
    return X, torch.tensor(etiquetas)


X, y = dataset(100)
Xt, yt = dataset(20)

model = GestureTransformer(n_classes=3)
print("Forma de entrada:", tuple(X.shape), "| salida:", tuple(model(X[:4]).shape))
print("Parámetros:", sum(p.numel() for p in model.parameters()))

opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for ep in range(30):
    model.train()
    perm = torch.randperm(len(X))
    for i in range(0, len(X), 32):
        idx = perm[i:i + 32]
        opt.zero_grad()
        loss = loss_fn(model(X[idx]), y[idx])
        loss.backward()
        opt.step()
    if ep % 5 == 0 or ep == 29:
        model.eval()
        with torch.no_grad():
            acc = (model(Xt).argmax(1) == yt).float().mean().item()
        print(f"epoch {ep:2d} | loss {loss.item():.3f} | acc en prueba {acc:.2f}")