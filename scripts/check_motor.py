
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from melchior.macros import cargar_catalogo 
from melchior.motor import Motor 

cargar_catalogo("acciones.json")
FPS = 15.0
CFG = {"gestos": {"gesto_armado": "palma", "segundos_armado": 5},
       "reconocimiento": {"predicciones_consecutivas": 2, "cooldown_segundos": 2.0},
       "confirmacion": {"gesto": "pulgar", "segundos_mantener": 2.0, "segundos_limite": 6.0},
       "deslizar": {}, "poses_estaticas": {}}
A = lambda n: {"tipo": "accion", "nombre": n}
MACROS = {"puno": A("reproducir_pausar"), "shaka": A("captura_pantalla"), "cuernos": A("apagar"),
          "abierta_derecha": A("diapositiva_siguiente"), "abierta_izquierda": A("diapositiva_anterior"),
          "paz_arriba": A("scroll_arriba"), "roto": A("no_existe_en_el_catalogo")}

BASES = {5: (0.4, -1.0), 9: (0.1, -1.05), 13: (-0.2, -1.0), 17: (-0.4, -0.9)}
PUNTAS = {5: 8, 9: 12, 13: 16, 17: 20}
RATIOS = {"abierta": (2, 2, 2, 2), "paz": (2, 2, 1.1, 1.1), "puno": (1.1, 1.1, 1.1, 1.1),
          "shaka": (1.1, 1.1, 1.1, 2.0), "cuernos": (2.0, 1.1, 1.1, 2.0)}
PULGAR_EXTENDIDO = {"abierta", "shaka"}


def mano(cx, cy=240.0, pose="abierta", s=100.0):
    kp = np.zeros((21, 2), np.float32)
    for (b, (bx, by)), r in zip(BASES.items(), RATIOS[pose]):
        kp[b] = (bx * s, by * s)
        kp[PUNTAS[b]] = kp[b] * r
    kp[4] = (-1.6, -0.2) if pose in PULGAR_EXTENDIDO else (0.0, -0.6)
    kp[4] = kp[4] * s
    kp += np.array([cx, cy], np.float32)
    return {"kp": kp, "mundo": None, "conf": 0.9, "cx": float(kp[:, 0].mean()), "lado": "derecha", "lado_mp": None}


def lineal(x0, x1, n, y=240.0):
    return [(x0 + (x1 - x0) * i / (n - 1), y) for i in range(n)]


def sim(escena, macros=None, cfg=CFG):
    motor, out = Motor(cfg, MACROS if macros is None else macros), []
    for i, (m, g) in enumerate(escena):
        for ev in motor.actualizar(m, g, i / FPS, prediccion_nueva=(i % 2 == 0)):
            out.append((ev[0], ev[1] if len(ev) > 1 else None))
    return out


quieto = lambda pose="abierta", g=None, n=15: [(mano(320, 240, pose), g)] * n
armar = quieto("abierta", "palma", 15)
def mov(pose, x0, x1, g=None, n=6):
    return [(mano(x, y, pose), g) for x, y in lineal(x0, x1, n)]
def acciones(res):
    return [n for t, n in res if t == "accion"]

r = sim(armar + quieto("abierta", None, 4) + mov("abierta", 320, 160))
assert ("armado", None) in r and r.count(("armado", None)) == 1, r
assert ("deslizamiento", "abierta_derecha") in r and acciones(r) == ["abierta_derecha"], r
r = sim(armar + quieto("abierta", None, 4) + mov("abierta", 320, 480))
assert acciones(r) == ["abierta_izquierda"], r
r = sim(quieto("abierta", None, 8) + mov("abierta", 320, 160))
assert ("bloqueado", "abierta_derecha") in r and acciones(r) == [], r
r = sim(armar + quieto("abierta", None, 100) + mov("abierta", 320, 160))
assert acciones(r) == [] and ("bloqueado", "abierta_derecha") in r, r
r = sim(armar + quieto("abierta", None, 4) + mov("abierta", 320, 160) + mov("abierta", 160, 320))
assert acciones(r) == ["abierta_derecha"], r
r = sim(armar + quieto("paz", None, 4) + [(mano(320, y, "paz"), None) for y in np.linspace(300, 140, 6)])
assert acciones(r) == ["paz_arriba"], r
r = sim(armar + quieto("puno", None, 4) + mov("puno", 320, 160))
assert acciones(r) == [], r
r = sim(armar + quieto("puno", "puno", 75))
assert acciones(r) == ["puno"], r
r = sim(armar + quieto("abierta", None, 4) + mov("abierta", 320, 160, g="puno") + [(mano(160, 240), "puno")] * 2)
assert acciones(r) == ["abierta_derecha"], r
r = sim(armar + quieto("shaka", None, 20))
assert acciones(r) == ["shaka"], r
r = sim(armar + quieto("shaka", None, 2) + mov("shaka", 320, 160))
assert acciones(r) == [], r
r = sim(armar + quieto("cuernos", None, 25))
assert ("confirmar", "cuernos") in r and acciones(r) == [], r
r = sim(armar + quieto("cuernos", None, 20) + quieto("puno", "pulgar", 38))
assert ("confirmado", "cuernos") in r and acciones(r) == [], r
r = sim(armar + quieto("cuernos", None, 20) + quieto("puno", None, 120))
assert ("confirmar", "cuernos") in r and ("cancelado", "no se confirmó a tiempo") in r, r
r = sim(armar + quieto("cuernos", None, 20) + quieto("abierta", None, 4) + mov("abierta", 320, 160))
assert ("deslizamiento", "abierta_derecha") not in r and acciones(r) == [], r
r = sim([(mano(x, 240, "abierta"), "palma") for x, _ in lineal(400, 330, 10)] * 2)
assert ("armado", None) in r, r
r = sim(armar + quieto("puno", "roto", 20))
assert acciones(r) == [], r
r = sim(armar + [(None, None)] * 10 + quieto("puno", "puno", 20))
assert acciones(r) == ["puno"], r

print("TODO OK (18 escenarios)")
