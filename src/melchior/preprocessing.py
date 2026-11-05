"""Preprocesamiento de secuencias de keypoints (se usa igual en entrenamiento e inferencia)."""
import numpy as np

NUM_KEYPOINTS = 21
SEQ_LEN = 30
FEATURE_DIM = NUM_KEYPOINTS * 2 + 2  # 42 keypoints relativos + 2 de trayectoria de la muñeca
WRIST, MIDDLE_MCP = 0, 9


def fill_gaps(seq: np.ndarray, max_gap: int = 3):
    """Interpola linealmente los frames sin detección (NaN).

    seq: (T, 21, 2) con NaN en los frames sin mano.
    Devuelve la secuencia completa o None si hay un hueco mayor a max_gap
    o si no hay ninguna detección.
    """
    seq = np.asarray(seq, dtype=np.float32).copy()
    missing = np.isnan(seq).any(axis=(1, 2))
    if missing.all():
        return None
    run = 0
    for m in missing:
        run = run + 1 if m else 0
        if run > max_gap:
            return None
    if not missing.any():
        return seq
    idx = np.arange(len(seq))
    good = idx[~missing]
    for k in range(seq.shape[1]):
        for c in range(seq.shape[2]):
            seq[:, k, c] = np.interp(idx, good, seq[good, k, c])
    return seq


def normalize_sequence(seq: np.ndarray) -> np.ndarray:
    """(T, 21, 2) -> (T, 44).

    - Resta la muñeca en cada frame (invariancia a la posición).
    - Divide por el tamaño de la mano (distancia muñeca-base del dedo medio).
    - Añade la trayectoria de la muñeca respecto al primer frame (para gestos dinámicos).
    """
    seq = np.asarray(seq, dtype=np.float32)
    t = len(seq)
    rel = seq - seq[:, WRIST:WRIST + 1, :]
    size = np.linalg.norm(seq[:, MIDDLE_MCP, :] - seq[:, WRIST, :], axis=1)
    scale = max(float(np.median(size)), 1e-6)
    rel = rel / scale
    traj = (seq[:, WRIST, :] - seq[0, WRIST, :]) / scale
    return np.concatenate([rel.reshape(t, -1), traj], axis=1).astype(np.float32)
