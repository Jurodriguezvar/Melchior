"""Paso 3: grabar muestras de un gesto (secuencias de 30 frames de keypoints).

Uso:  python scripts/record.py --gesto puno
  ESPACIO = grabar una muestra | q = salir
Guarda data/<gesto>/<sesion>_<n>.npy con forma (30, 21, 2); los frames sin mano quedan en NaN.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.keypoints import HandKeypointExtractor  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--gesto", required=True)
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
L = cfg["secuencia"]["longitud"]
extractor = HandKeypointExtractor(cfg["yolo"]["pesos"], cfg["yolo"]["confianza_minima"])
cap = cv2.VideoCapture(cfg["camara"]["indice"])

salida = Path("data") / args.gesto
salida.mkdir(parents=True, exist_ok=True)
sesion = datetime.now().strftime("%Y%m%d-%H%M%S")
n = len(list(salida.glob("*.npy")))

while True:
    ok, frame = cap.read()
    if not ok:
        break
    kp, _ = extractor.extract(frame)
    cv2.putText(frame, f"{args.gesto} | muestras: {n} | ESPACIO=grabar q=salir", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("MELCHIOR - grabacion", frame)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord(" "):
        muestra = []
        while len(muestra) < L:
            ok, frame = cap.read()
            if not ok:
                break
            kp, _ = extractor.extract(frame)
            muestra.append(kp if kp is not None else np.full((21, 2), np.nan, np.float32))
            cv2.putText(frame, f"REC {len(muestra)}/{L}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("MELCHIOR - grabacion", frame)
            cv2.waitKey(1)
        if len(muestra) == L:
            np.save(salida / f"{sesion}_{n:03d}.npy", np.stack(muestra))
            n += 1
        time.sleep(0.3)

cap.release()
cv2.destroyAllWindows()
