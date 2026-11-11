import glob
import numpy as np

archivos = sorted(glob.glob("data/*/*.npy"))
print("Archivos:", len(archivos))
for f in archivos[:10]:
    a = np.load(f)
    perdidos = int(np.isnan(a).any(axis=(1, 2)).sum())
    print(f, a.shape, "| frames sin mano:", perdidos)