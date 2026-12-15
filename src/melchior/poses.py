import numpy as np

DEDOS = {"indice": (5, 8), "medio": (9, 12), "anular": (13, 16), "menique": (17, 20)}
CENTRO_PALMA = [0, 5, 9, 13, 17]


def razones(pts):
    muneca = pts[0]
    out = {}
    for nombre, (base, punta) in DEDOS.items():
        d_base = float(np.linalg.norm(pts[base] - muneca))
        d_punta = float(np.linalg.norm(pts[punta] - muneca))
        out[nombre] = d_punta / max(d_base, 1e-6)
    return out


def razones_mano(mano):
    pts = mano["mundo"] if mano.get("mundo") is not None else mano["kp"]
    return razones(pts)


def palma_abierta(r, ext=1.6):
    return all(v >= ext for v in r.values())


def pose_paz(r, ext=1.6, dob=1.35):
    return (r["indice"] >= ext and r["medio"] >= ext
            and r["anular"] <= dob and r["menique"] <= dob)


def palma_al_frente(kp, lado):
    v5, v17 = kp[5] - kp[0], kp[17] - kp[0]
    cruz = float(v5[0] * v17[1] - v5[1] * v17[0])
    return cruz < 0 if lado == "derecha" else cruz > 0


def tamano_mano(kp):
    return float(np.linalg.norm(kp[9] - kp[0]))


def centro_palma(kp):
    return kp[CENTRO_PALMA].mean(axis=0)


def asignar_roles(manos, mano_mod="izquierda"):
    if not manos:
        return None, None
    if len(manos) == 1:
        m = manos[0]
        return (m, None) if m["lado"] == mano_mod else (None, m)
    izq = [m for m in manos if m["lado"] == "izquierda"]
    der = [m for m in manos if m["lado"] == "derecha"]
    if len(izq) == 1 and len(der) == 1:
        tu_izq, tu_der = izq[0], der[0]
    else:
        ordenadas = sorted(manos, key=lambda m: m["cx"])
        tu_izq, tu_der = ordenadas[-1], ordenadas[0]
    return (tu_izq, tu_der) if mano_mod == "izquierda" else (tu_der, tu_izq)
