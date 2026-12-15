
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.deslizar import DetectorDeslizar  # noqa: E402

FPS = 15.0
BASES = {5: (0.4, -1.0), 9: (0.1, -1.05), 13: (-0.2, -1.0), 17: (-0.4, -0.9)}
PUNTAS = {5: 8, 9: 12, 13: 16, 17: 20}
POSES = {"abierta": (2.0, 2.0, 2.0, 2.0), "paz": (2.0, 2.0, 1.1, 1.1), "tres": (2.0, 2.0, 2.0, 1.1),
         "puno": (1.1, 1.1, 1.1, 1.1)}


def mano(cx, cy=240.0, pose="abierta", s=100.0):
    kp = np.zeros((21, 2), np.float32)
    for (b, (bx, by)), ratio in zip(BASES.items(), POSES["abierta" if pose == "pellizco" else pose]):
        kp[b] = (bx * s, by * s)
        kp[PUNTAS[b]] = kp[b] * ratio
    kp[4] = (-1.0 * s, -0.3 * s)                      
    if pose == "pellizco":
        kp[4] = kp[8] + np.array([4.0, 6.0], np.float32)   
    kp += np.array([cx, cy], np.float32)
    return {"kp": kp, "mundo": None, "conf": 0.9, "cx": float(kp[:, 0].mean()), "lado": "derecha", "lado_mp": None}


def correr(trayecto, pose="abierta", fps=FPS, **cfg):
    det, out = DetectorDeslizar(cfg), []
    for i, p in enumerate(trayecto):
        m = None if p is None else mano(p[0], p[1], pose)
        ev = det.actualizar(m, i / fps)
        if ev:
            out.append((ev["pose"], ev["direccion"]))
    return out


def lineal(x0, y0, x1, y1, n):
    return [(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * i / (n - 1)) for i in range(n)]


quieto = [(320, 240)] * 6
assert correr(quieto + lineal(320, 240, 160, 240, 6)) == [("abierta", "derecha")]
assert correr(quieto + lineal(320, 240, 480, 240, 6)) == [("abierta", "izquierda")]
assert correr(quieto + lineal(320, 300, 320, 140, 6)) == [("abierta", "arriba")]
assert correr(quieto + lineal(320, 180, 320, 340, 6)) == [("abierta", "abajo")]
assert correr(quieto + lineal(320, 240, 160, 240, 6), camara_espejo=True) == [("abierta", "izquierda")]
assert correr(quieto + lineal(320, 300, 320, 140, 6), camara_espejo=True) == [("abierta", "arriba")]
assert correr(quieto * 5) == []
assert correr(quieto + lineal(320, 240, 160, 240, 30)) == []
assert correr(quieto + lineal(320, 300, 200, 180, 6)) == []
assert correr(quieto + lineal(320, 240, 290, 240, 6)) == []
assert correr(quieto + lineal(320, 240, 160, 240, 6) + lineal(160, 240, 320, 240, 6)) == [("abierta", "derecha")]
vuelta_lenta = lineal(240, 240, 400, 240, 24)                                
assert correr(quieto + lineal(400, 240, 240, 240, 6) + vuelta_lenta + lineal(400, 240, 240, 240, 6)) \
    == [("abierta", "derecha")] * 2
assert correr(quieto + lineal(320, 240, 160, 240, 6), pose="paz") == [("paz", "derecha")]
assert correr(quieto + lineal(320, 240, 160, 240, 6), pose="tres") == [("tres", "derecha")]
assert correr(quieto + lineal(320, 240, 160, 240, 6), pose="pellizco") == [("pellizco", "derecha")]
assert correr(quieto + lineal(320, 240, 160, 240, 6), pose="puno") == [(None, "derecha")]
assert correr(quieto + lineal(320, 240, 250, 240, 3) + [None] + lineal(250, 240, 160, 240, 3)) == []
def grande(tray):
    det, out = DetectorDeslizar({}), []
    for i, p in enumerate(tray):
        ev = det.actualizar(mano(p[0], p[1], s=200.0), i / FPS)
        if ev:
            out.append(ev["direccion"])
    return out
assert grande(quieto + lineal(320, 240, 160, 240, 6)) == []                      
assert grande(quieto + lineal(480, 240, 160, 240, 6)) == ["derecha"]            

print("TODO OK (17 escenarios)")
