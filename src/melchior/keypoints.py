"""Extracción de los 21 keypoints de la mano con YOLO pose."""
import numpy as np
from ultralytics import YOLO


class HandKeypointExtractor:
    def __init__(self, weights: str, min_conf: float = 0.5):
        self.model = YOLO(weights)
        self.min_conf = min_conf

    def extract(self, frame):
        """Devuelve (keypoints (21, 2), resultado de YOLO) o (None, resultado) si no hay mano fiable."""
        res = self.model(frame, verbose=False)[0]
        if len(res.boxes) == 0 or res.keypoints is None:
            return None, res
        kp = res.keypoints.xy[0].cpu().numpy().astype(np.float32)
        conf = res.keypoints.conf
        if conf is not None and float(conf[0].mean()) < self.min_conf:
            return None, res
        return kp, res
