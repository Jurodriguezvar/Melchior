"""Paso 2: comprobar el detector YOLO pose con tu cámara.

Muestra los 21 puntos numerados y los FPS. Verifica el orden de los puntos
(0 muñeca, 4 punta del pulgar, 8 índice, 12 medio, 16 anular, 20 meñique).
Salir con 'q'.
"""
import sys
import time
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.keypoints import HandKeypointExtractor  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
extractor = HandKeypointExtractor(cfg["yolo"]["pesos"], cfg["yolo"]["confianza_minima"])
cap = cv2.VideoCapture(cfg["camara"]["indice"])
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camara"]["ancho"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camara"]["alto"])

t0, frames = time.time(), 0
while True:
    ok, frame = cap.read()
    if not ok:
        print("No se pudo leer la cámara")
        break
    kp, _ = extractor.extract(frame)
    if kp is not None:
        for i, (x, y) in enumerate(kp):
            cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 0), -1)
            cv2.putText(frame, str(i), (int(x) + 4, int(y) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    frames += 1
    fps = frames / (time.time() - t0)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("MELCHIOR - prueba de keypoints", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
