
import time

import numpy as np

CONEXIONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11),
              (11, 12), (13, 14), (14, 15), (15, 16), (17, 18), (18, 19), (19, 20),
              (5, 9), (9, 13), (13, 17), (0, 17)]


class HandKeypointExtractor:
    def __init__(self, model_path, num_hands=1, min_detection=0.5, min_presence=0.5,
                 min_tracking=0.5, invertir_lateralidad=True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        opciones = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking)
        self._detector = vision.HandLandmarker.create_from_options(opciones)
        self._invertir = invertir_lateralidad
        self._t0 = time.monotonic()
        self._ultimo_ts = -1

    def _detectar(self, frame):
        import cv2
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        imagen = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int((time.monotonic() - self._t0) * 1000), self._ultimo_ts + 1)  
        self._ultimo_ts = ts
        return self._detector.detect_for_video(imagen, ts)

    def extract_all(self, frame):
        res = self._detectar(frame)
        h, w = frame.shape[:2]
        mundos = getattr(res, "hand_world_landmarks", None) or []
        manos = []
        for k, lm in enumerate(res.hand_landmarks):
            kp = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
            mundo = None
            if k < len(mundos) and mundos[k]:
                mundo = np.array([[p.x, p.y, p.z] for p in mundos[k]], dtype=np.float32)
            lado_mp, conf = None, 0.0
            if res.handedness and k < len(res.handedness) and res.handedness[k]:
                cat = res.handedness[k][0]
                lado_mp, conf = cat.category_name, float(cat.score)
            lado = None
            if lado_mp is not None:
                es_izq = (lado_mp == "Left")
                if self._invertir:
                    es_izq = not es_izq
                lado = "izquierda" if es_izq else "derecha"
            manos.append({"kp": kp, "mundo": mundo, "conf": conf, "cx": float(kp[:, 0].mean()),
                          "lado": lado, "lado_mp": lado_mp})
        manos.sort(key=lambda m: m["cx"])
        return manos, res

    def extract(self, frame):
        manos, res = self.extract_all(frame)
        if not manos:
            return None, res
        mejor = max(manos, key=lambda m: m["conf"])
        return mejor["kp"], res


def crear_extractor(cfg, num_hands=None):
    c = cfg["mediapipe"]
    return HandKeypointExtractor(
        c["modelo"],
        num_hands=num_hands or c.get("num_manos", 2),
        min_detection=c.get("confianza_deteccion", 0.5),
        min_presence=c.get("confianza_presencia", 0.5),
        min_tracking=c.get("confianza_seguimiento", 0.5),
        invertir_lateralidad=c.get("invertir_lateralidad", True))
