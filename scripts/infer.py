"""Etapas 8-9: reconocimiento en vivo con armado y macros.

python scripts/infer.py          -> solo SIMULA las acciones (print)
python scripts/infer.py --real   -> las ejecuta de verdad
"""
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
from melchior.keypoints import HandKeypointExtractor
from melchior.macros import cargar_macros, ejecutar
from melchior.model import GestureTransformer
from melchior.preprocessing import fill_gaps, normalize_sequence

parser = argparse.ArgumentParser()
parser.add_argument("--real", action="store_true", help="ejecutar las acciones de verdad")
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
rec = cfg["reconocimiento"]
GESTO_ARMADO = cfg["gestos"]["gesto_armado"]
SEG_ARMADO = cfg["gestos"]["segundos_armado"]
PASO = 2  # se predice una vez cada 2 frames

macros = cargar_macros("macros.json")

# ---------- cargar el último modelo entrenado ----------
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
sin_macro = [e for e in etiquetas if e not in macros and e not in ("ninguno", GESTO_ARMADO)]
sin_modelo = [g for g in macros if g not in etiquetas]
if sin_macro:
    print("Gestos entrenados SIN macro:", sin_macro)
if sin_modelo:
    print("Macros SIN gesto entrenado (no se activarán):", sin_modelo)
print("MODO:", "REAL" if args.real else "SIMULACION (usa --real para ejecutar)")

model = GestureTransformer(n_classes=len(etiquetas), seq_len=W)
model.load_state_dict(torch.load(ruta_pesos, map_location="cpu"))
model.eval()

extractor = HandKeypointExtractor(cfg["yolo"]["pesos"], cfg["yolo"]["confianza_minima"])
cap = cv2.VideoCapture(cfg["camara"]["indice"])


# ---------- ejecución de macros ----------
def correr(macro):
    try:
        ejecutar(macro)
    except Exception as e:  # p. ej. el freno de seguridad de pyautogui
        print("Error al ejecutar la macro:", e)


def lanzar(gesto, macro):
    if macro.get("requiere_confirmacion"):
        print(f"[IGNORADA] {gesto}: requiere confirmación (aún no implementada)")
        return False
    if args.real:
        threading.Thread(target=correr, args=(macro,), daemon=True).start()
        print(f"[EJECUTADA] {gesto}")
    else:
        print(f"[SIMULADA] {gesto}")
    return True


# ---------- estado ----------
ventana = deque(maxlen=W)
frames = 0
probs = None
gesto_actual, consecutivas = None, 0
gesto_visible = None
armado_hasta = 0.0
ultimo_por_gesto = {}
disparado = None          # gesto ya ejecutado y aún sostenido (para repetir: false)
ultimo_aviso = 0.0
mensaje, mensaje_hasta = "", 0.0
t0 = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    kp, _ = extractor.extract(frame)
    ventana.append(kp if kp is not None else np.full((21, 2), np.nan, np.float32))
    frames += 1

    if kp is None:
        probs, gesto_actual, consecutivas, gesto_visible = None, None, 0, None
    else:
        for px, py in kp:
            cv2.circle(frame, (int(px), int(py)), 3, (0, 255, 0), -1)

        if len(ventana) == W and frames % PASO == 0:
            seq = fill_gaps(np.stack(ventana), cfg["secuencia"]["max_hueco"])
            if seq is None:
                probs, gesto_visible = None, None
            else:
                entrada = torch.tensor(normalize_sequence(seq))[None]
                with torch.no_grad():
                    probs = torch.softmax(model(entrada), dim=1)[0].numpy()
                i = int(probs.argmax())
                gesto = etiquetas[i] if (probs[i] >= rec["umbral_confianza"]
                                         and etiquetas[i] != "ninguno") else None
                gesto_visible = gesto

                if gesto != disparado:
                    disparado = None            # soltó el gesto: puede volver a disparar
                if gesto and gesto == gesto_actual:
                    consecutivas += 1
                else:
                    consecutivas = 1 if gesto else 0
                gesto_actual = gesto

                ahora = time.time()
                if gesto and consecutivas >= rec["predicciones_consecutivas"]:
                    if gesto == GESTO_ARMADO:
                        if ahora >= armado_hasta:
                            print("[ARMADO]")
                        armado_hasta = ahora + SEG_ARMADO
                        consecutivas = 0
                    elif gesto in macros:
                        macro = macros[gesto]
                        cd = macro.get("cooldown", rec["cooldown_segundos"])
                        if ahora >= armado_hasta:
                            if ahora - ultimo_aviso > 2:
                                print(f"[BLOQUEADO] {gesto}: haz '{GESTO_ARMADO}' primero")
                                ultimo_aviso = ahora
                            mensaje, mensaje_hasta = f"BLOQUEADO: haz {GESTO_ARMADO}", ahora + 1.0
                        elif (ahora - ultimo_por_gesto.get(gesto, 0.0) >= cd
                              and not (disparado == gesto and not macro.get("repetir", True))):
                            if lanzar(gesto, macro):
                                mensaje, mensaje_hasta = f"ACCION: {gesto}", ahora + 1.5
                            ultimo_por_gesto[gesto] = ahora
                            disparado = gesto
                            armado_hasta = ahora + SEG_ARMADO   # cada acción renueva el armado
                            consecutivas = 0

    # ---------- dibujo ----------
    fps = frames / (time.time() - t0)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    if probs is not None:
        for j, nombre in enumerate(etiquetas):
            cv2.putText(frame, f"{nombre}: {probs[j]:.2f}", (10, 50 + 22 * j),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    y_base = 50 + 22 * len(etiquetas)
    if gesto_visible:
        cv2.putText(frame, f"GESTO: {gesto_visible}", (10, y_base + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    restante = armado_hasta - time.time()
    if restante > 0:
        cv2.putText(frame, f"ARMADO {restante:.1f}s", (10, y_base + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.putText(frame, f"BLOQUEADO ({GESTO_ARMADO} para armar)", (10, y_base + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2)
    if time.time() < mensaje_hasta:
        cv2.putText(frame, mensaje, (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.imshow("MELCHIOR - reconocimiento", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()