
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.keypoints import CONEXIONES, crear_extractor 
from melchior.preprocessing import fill_gaps  

parser = argparse.ArgumentParser()
parser.add_argument("--gesto", required=True)
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
L = cfg["secuencia"]["longitud"]
extractor = crear_extractor(cfg, num_hands=1)    
cap = cv2.VideoCapture(cfg["camara"]["indice"])
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camara"]["ancho"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camara"]["alto"])

salida = Path("data") / args.gesto
salida.mkdir(parents=True, exist_ok=True)
sesion = datetime.now().strftime("%Y%m%d-%H%M%S")
n = len(list(salida.glob("*.npy")))


def dibujar(frame, kp):
    if kp is None:
        return
    pts = [(int(x), int(y)) for x, y in kp]
    for a, b in CONEXIONES:
        cv2.line(frame, pts[a], pts[b], (0, 0, 255), 2)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 255, 0), -1)


while True:
    ok, frame = cap.read()
    if not ok:
        break
    kp, _ = extractor.extract(frame)
    dibujar(frame, kp)         
    cv2.putText(frame, f"{args.gesto} | muestras: {n} | ESPACIO=grabar q=salir", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("MELCHIOR - grabacion", frame)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord("q"):
        break
    if tecla == ord(" "):
        t_inicio = time.time()
        muestra = []
        while len(muestra) < L:
            ok, frame = cap.read()
            if not ok:
                break
            kp, _ = extractor.extract(frame)
            muestra.append(kp if kp is not None else np.full((21, 2), np.nan, np.float32))
            dibujar(frame, kp)
            cv2.putText(frame, f"REC {len(muestra)}/{L}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow("MELCHIOR - grabacion", frame)
            cv2.waitKey(1)
        if len(muestra) == L:
            arr = np.stack(muestra)
            if fill_gaps(arr, cfg["secuencia"]["max_hueco"]) is None:
                print("DESCARTADA: se perdió la mano demasiados frames. Repite con la mano a la vista.")
            else:
                np.save(salida / f"{sesion}_{n:03d}.npy", arr)
                n += 1
                print(f"Muestra {n} guardada ({time.time() - t_inicio:.1f} s)")
        time.sleep(0.3)

cap.release()
cv2.destroyAllWindows()
