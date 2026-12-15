import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.keypoints import CONEXIONES, crear_extractor
from melchior.macros import cargar_catalogo, cargar_macros, ejecutar
from melchior.model import GestureTransformer
from melchior.motor import Motor, gestos_posibles
from melchior.preprocessing import fill_gaps, normalize_sequence

parser = argparse.ArgumentParser()
parser.add_argument("--real", action="store_true", help="ejecutar las acciones de verdad")
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
rec = cfg["reconocimiento"]
GESTO_ARMADO = cfg["gestos"]["gesto_armado"]
PASO = 2  

macros = cargar_macros("macros.json")
cargar_catalogo("acciones.json")
motor = Motor(cfg, macros)

#  cargar el último modelo entrenado 
pesos = sorted(Path("models").glob("transformer_v*.pt"), key=lambda p: int(p.stem.split("_v")[1]))
if not pesos:
    raise SystemExit("No hay modelos en models/. Ejecuta primero scripts/train.py")
ruta_pesos = pesos[-1]
version = ruta_pesos.stem.split("_v")[1]
etiquetas = json.load(open(f"models/labels_v{version}.json", encoding="utf-8"))
meta_path = Path(f"models/meta_v{version}.json")
W = json.load(open(meta_path, encoding="utf-8"))["ventana"] if meta_path.exists() else 30
print(f"Modelo: {ruta_pesos.name} | clases: {etiquetas} | ventana: {W} frames")

if GESTO_ARMADO not in etiquetas:
    raise SystemExit(f"El gesto de armado '{GESTO_ARMADO}' no está entre las clases del modelo.")
posibles = gestos_posibles(etiquetas)
huerfanas = [g for g in macros if g not in posibles]
if huerfanas:
    print("AVISO: macros cuyo gesto no existe (revisa el nombre):", huerfanas)
print("Gestos del modelo con macro   :", sorted(g for g in etiquetas if g in macros))
print("Poses quietas con macro       :", sorted(g for g in ("shaka", "cuernos") if g in macros))
print("Deslizamientos con macro      :", sum(1 for g in macros if "_" in g and g in posibles and g not in etiquetas))
if motor.conf.gesto not in etiquetas:
    print(f"AVISO: el gesto de confirmación '{motor.conf.gesto}' no está entre las clases; no se podrá confirmar.")
print("MODO:", "REAL" if args.real else "SIMULACION (usa --real para ejecutar)")

model = GestureTransformer(n_classes=len(etiquetas), seq_len=W)
model.load_state_dict(torch.load(ruta_pesos, map_location="cpu"))
model.eval()

if args.real:
    from melchior import teclado
    teclado.obtener()  

extractor = crear_extractor(cfg, num_hands=1)
cap = cv2.VideoCapture(cfg["camara"]["indice"])
cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["camara"]["ancho"])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["camara"]["alto"])


#  macros 
def correr(macro):
    try:
        ejecutar(macro)
    except Exception as e: 
        print("Error al ejecutar la macro:", e)


def lanzar(gesto, macro):
    if args.real:
        threading.Thread(target=correr, args=(macro,), daemon=True).start()
        print(f"[EJECUTADA] {gesto}")
    else:
        print(f"[SIMULADA] {gesto}")


#  estado 
NAN = np.full((21, 2), np.nan, np.float32)
ventana = deque(maxlen=W)
frames = 0
probs, gesto_modelo = None, None
mensaje, mensaje_hasta = "", 0.0
t0 = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = time.monotonic()
    manos, _ = extractor.extract_all(frame)
    mano = manos[0] if manos else None
    ventana.append(mano["kp"] if mano is not None else NAN)
    frames += 1

    nueva = False
    if mano is None:
        probs, gesto_modelo = None, None
    else:
        pts = [(int(px), int(py)) for px, py in mano["kp"]]
        for a, b in CONEXIONES:
            cv2.line(frame, pts[a], pts[b], (0, 0, 255), 2)
        for p in pts:
            cv2.circle(frame, p, 3, (0, 255, 0), -1)
        if len(ventana) == W and frames % PASO == 0:
            nueva = True
            seq = fill_gaps(np.stack(ventana), cfg["secuencia"]["max_hueco"])
            if seq is None:
                probs, gesto_modelo = None, None
            else:
                entrada = torch.tensor(normalize_sequence(seq))[None]
                with torch.no_grad():
                    probs = torch.softmax(model(entrada), dim=1)[0].numpy()
                i = int(probs.argmax())
                ok_g = probs[i] >= rec["umbral_confianza"] and etiquetas[i] != "ninguno"
                gesto_modelo = etiquetas[i] if ok_g else None

    for ev in motor.actualizar(mano, gesto_modelo, t, nueva):
        tipo = ev[0]
        if tipo == "armado":
            print("[ARMADO]")
        elif tipo == "bloqueado":
            print(f"[BLOQUEADO] {ev[1]}: haz '{GESTO_ARMADO}' primero")
            mensaje, mensaje_hasta = f"BLOQUEADO: haz {GESTO_ARMADO}", t + 1.0
        elif tipo == "deslizamiento":
            print(f"[DESLIZA] {ev[1]}" + ("" if ev[2] else "  (sin macro)"))
            mensaje, mensaje_hasta = f"DESLIZA: {ev[1]}", t + 0.8
        elif tipo == "accion":
            lanzar(ev[1], ev[2])
            mensaje, mensaje_hasta = f"ACCION: {ev[1]}", t + 1.5
        elif tipo == "confirmar":
            c = motor.conf
            print(f"[CONFIRMAR] {ev[1]}: mantén '{c.gesto}' {c.mantener:.0f} s (límite {c.limite:.0f} s)")
        elif tipo == "confirmado":
            print(f"[CONFIRMADO] {ev[1]}")
            lanzar(ev[1], ev[2])
            mensaje, mensaje_hasta = f"CONFIRMADO: {ev[1]}", t + 2.0
        elif tipo == "cancelado":
            print(f"[CANCELADO] {ev[1]}")
            mensaje, mensaje_hasta = "CANCELADO", t + 1.5

    #  dibujo 
    fps = frames / (time.time() - t0)
    dx, dy = motor.deslizar.desplazamiento
    cv2.putText(frame, f"FPS: {fps:.1f} | pose: {motor.deslizar.pose} | mov: ({dx:+.1f},{dy:+.1f})", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    if probs is not None:
        for j, nombre in enumerate(etiquetas):
            cv2.putText(frame, f"{nombre}: {probs[j]:.2f}", (10, 50 + 22 * j),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    y_base = 50 + 22 * len(etiquetas)
    if motor.gesto_visible:
        cv2.putText(frame, f"GESTO: {motor.gesto_visible}", (10, y_base + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    restante = motor.armado_hasta - t
    if restante > 0:
        cv2.putText(frame, f"ARMADO {restante:.1f}s", (10, y_base + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, f"BLOQUEADO ({GESTO_ARMADO} para armar)", (10, y_base + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)
    if motor.conf.pendiente:
        mantenido, queda = motor.conf.progreso(t)
        cv2.putText(frame, f"CONFIRMAR {motor.conf.nombre}: manten {motor.conf.gesto} ({queda:.0f}s)",
                    (10, y_base + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.rectangle(frame, (10, y_base + 85), (210, y_base + 97), (255, 255, 255), 1)
        cv2.rectangle(frame, (10, y_base + 85), (10 + int(200 * mantenido), y_base + 97), (0, 0, 255), -1)
    if t < mensaje_hasta:
        cv2.putText(frame, mensaje, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imshow("MELCHIOR - reconocimiento", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
