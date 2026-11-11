import glob
from collections import Counter
from pathlib import Path

import numpy as np


def racha_maxima(faltan):
    mejor = actual = 0
    for f in faltan:
        actual = actual + 1 if f else 0
        mejor = max(mejor, actual)
    return mejor


resumen = {}
for f in sorted(glob.glob("data/*/*.npy")):
    clase = Path(f).parent.name
    a = np.load(f)
    r = resumen.setdefault(clase, Counter())
    r["total"] += 1
    if a.shape != (30, 21, 2):
        r["forma_rara"] += 1
        continue
    faltan = np.isnan(a).any(axis=(1, 2))
    if faltan.all():
        r["mano_nunca_detectada"] += 1
    elif racha_maxima(faltan) > 3:
        r["hueco_largo"] += 1
    else:
        r["ok"] += 1

for clase, r in resumen.items():
    print(clase, dict(r))
    