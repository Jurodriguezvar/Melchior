"""Etapa 7 (v2): entrenar el transformer con ventanas cortas recortadas de las muestras."""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.model import GestureTransformer
from melchior.preprocessing import fill_gaps, normalize_sequence

parser = argparse.ArgumentParser()
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--paciencia", type=int, default=15)
parser.add_argument("--ventana", type=int, default=None, help="frames por ventana (por defecto, config.yaml)")
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
max_hueco = cfg["secuencia"]["max_hueco"]
L = cfg["secuencia"]["longitud"]
W = args.ventana or cfg["secuencia"]["ventana"]
S = cfg["secuencia"]["paso_ventana"]
if W > L:
    raise SystemExit(f"La ventana ({W}) no puede ser mayor que la muestra ({L}).")

rng = np.random.default_rng(0)
torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", device, "| ventana:", W, "frames | paso:", S)

# ---------- 1) Cargar muestras (archivo por archivo) ----------
data_dir = Path("data")
clases = sorted(d.name for d in data_dir.iterdir() if d.is_dir() and any(d.glob("*.npy")))
if len(clases) < 2:
    raise SystemExit("Necesitas al menos 2 gestos grabados en data/.")

archivos = []                       # (clase, sesion, secuencia rellenada (L, 21, 2))
descartadas = {c: 0 for c in clases}
for idx, clase in enumerate(clases):
    for f in sorted((data_dir / clase).glob("*.npy")):
        arr = np.load(f)
        if arr.shape != (L, 21, 2):
            descartadas[clase] += 1
            continue
        seq = fill_gaps(arr, max_hueco)
        if seq is None:
            descartadas[clase] += 1
            continue
        archivos.append((idx, f.name.split("_")[0], seq))

clase_f = np.array([a[0] for a in archivos])
ses_f = np.array([a[1] for a in archivos])
print("Clases:", clases)
for i, c in enumerate(clases):
    print(f"  {c}: {(clase_f == i).sum()} muestras válidas | {descartadas[c]} descartadas")

# ---------- 2) Dividir entrenamiento / validación POR ARCHIVO ----------
val_f = np.zeros(len(archivos), dtype=bool)
for i, c in enumerate(clases):
    idx_c = np.where(clase_f == i)[0]
    if len(idx_c) < 2:
        raise SystemExit(f"'{c}' tiene menos de 2 muestras válidas: graba más.")
    ses_c = sorted(set(ses_f[idx_c]))
    if len(ses_c) >= 2:
        val_f[idx_c[ses_f[idx_c] == ses_c[-1]]] = True
        print(f"  {c}: validación = sesión {ses_c[-1]}")
    else:
        n_val = max(1, int(round(0.2 * len(idx_c))))
        val_f[rng.choice(idx_c, n_val, replace=False)] = True
        print(f"  {c}: AVISO, solo 1 sesión; validación al azar ({n_val} archivos), la exactitud saldrá inflada")

# ---------- 3) Recortar ventanas ----------
Xt, yt, Xv, yv = [], [], [], []
for (c, _, seq), es_val in zip(archivos, val_f):
    for i in range(0, L - W + 1, S):
        w = normalize_sequence(seq[i:i + W])
        (Xv if es_val else Xt).append(w)
        (yv if es_val else yt).append(c)

if not Xt or not Xv:
    raise SystemExit("La división quedó vacía: graba más muestras o en más sesiones.")
Xt = torch.tensor(np.stack(Xt)).to(device)
yt_np = np.array(yt)
yt = torch.tensor(yt_np).to(device)
Xv = torch.tensor(np.stack(Xv)).to(device)
yv = torch.tensor(np.array(yv)).to(device)
print(f"Ventanas de entrenamiento: {len(yt)} | de validación: {len(yv)}")

# ---------- 4) Modelo ----------
model = GestureTransformer(n_classes=len(clases), seq_len=W).to(device)
conteo = np.bincount(yt_np, minlength=len(clases)).astype(np.float32)
pesos = conteo.sum() / (len(clases) * np.maximum(conteo, 1))
loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(pesos).to(device))
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)


def evaluar(Xe, ye):
    model.eval()
    with torch.no_grad():
        logits = model(Xe)
        return loss_fn(logits, ye).item(), (logits.argmax(1) == ye).float().mean().item(), logits.argmax(1)


# ---------- 5) Entrenamiento con parada anticipada ----------
mejor_acc, mejor_loss, mejor_estado, sin_mejora = -1.0, float("inf"), None, 0
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 32):
        idx = perm[i:i + 32]
        xb = Xt[idx] + 0.01 * torch.randn_like(Xt[idx])
        opt.zero_grad()
        loss = loss_fn(model(xb), yt[idx])
        loss.backward()
        opt.step()

    v_loss, v_acc, _ = evaluar(Xv, yv)
    if ep % 5 == 0:
        print(f"epoch {ep:3d} | loss entrenamiento {loss.item():.3f} | val loss {v_loss:.3f} | val acc {v_acc:.2f}")

    if v_acc > mejor_acc or (v_acc == mejor_acc and v_loss < mejor_loss):
        mejor_acc, mejor_loss = v_acc, v_loss
        mejor_estado, sin_mejora = copy.deepcopy(model.state_dict()), 0
    else:
        sin_mejora += 1
        if sin_mejora >= args.paciencia:
            print(f"Parada anticipada en la epoch {ep}")
            break

# ---------- 6) Resultados ----------
model.load_state_dict(mejor_estado)
_, acc, pred = evaluar(Xv, yv)
print(f"\nMejor exactitud en validación: {acc:.2f}  (azar: {1 / len(clases):.2f})")

cm = np.zeros((len(clases), len(clases)), dtype=int)
for real, p in zip(yv.cpu().numpy(), pred.cpu().numpy()):
    cm[real, p] += 1
print("Matriz de confusión (filas = real, columnas = predicho)")
print(" " * 14 + " ".join(f"{c[:8]:>8}" for c in clases))
for i, c in enumerate(clases):
    print(f"{c[:12]:>12}  " + " ".join(f"{v:>8}" for v in cm[i]))

# ---------- 7) Guardar con versión ----------
Path("models").mkdir(exist_ok=True)
version = 1
while Path(f"models/transformer_v{version}.pt").exists():
    version += 1
torch.save(mejor_estado, f"models/transformer_v{version}.pt")
with open(f"models/labels_v{version}.json", "w", encoding="utf-8") as f:
    json.dump(clases, f, ensure_ascii=False)
with open(f"models/meta_v{version}.json", "w", encoding="utf-8") as f:
    json.dump({"ventana": W}, f)
print(f"\nGuardado: models/transformer_v{version}.pt (+ labels y meta, ventana = {W})")