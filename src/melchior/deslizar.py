
from collections import Counter, deque

import numpy as np

from .poses import palma_abierta, pose_paz, razones_mano

CENTRO_PALMA = [0, 5, 9, 13, 17]
CONTRARIA = {"izquierda": "derecha", "derecha": "izquierda", "arriba": "abajo", "abajo": "arriba"}


def escala_mano(kp):
    """Tamaño de la mano en píxeles (el mayor entre muñeca-dedo medio y ancho de la palma)."""
    return max(float(np.linalg.norm(kp[9] - kp[0])), float(np.linalg.norm(kp[5] - kp[17])), 1e-6)


def centro_palma(kp):
    return kp[CENTRO_PALMA].mean(axis=0)


def clasificar_pose(mano, ext=1.6, dob=1.35, pellizco=0.35):
    kp = mano["kp"]
    r = razones_mano(mano)
    if float(np.linalg.norm(kp[4] - kp[8])) / escala_mano(kp) < pellizco:
        return "pellizco"
    if palma_abierta(r, ext):
        return "abierta"
    if r["indice"] >= ext and r["medio"] >= ext and r["anular"] >= ext and r["menique"] <= dob:
        return "tres"
    if pose_paz(r, ext, dob):
        return "paz"
    return None


class DetectorDeslizar:
    def __init__(self, cfg=None):
        c = cfg or {}
        self.espejo = c.get("camara_espejo", False)
        self.umbral = c.get("umbral", 1.2)               
        self.ventana = c.get("ventana", 0.35)            
        self.razon = c.get("razon_eje", 1.5)
        self.espera = c.get("espera", 0.5)
        self.bloqueo_op = c.get("bloqueo_contrario", 0.6)
        self.pose_min = c.get("pose_minima", 0.6)
        self.ext = c.get("umbral_extendido", 1.6)
        self.dob = c.get("umbral_doblado", 1.35)
        self.pellizco = c.get("umbral_pellizco", 0.35)
        self.pose = None                                
        self.desplazamiento = (0.0, 0.0)                 
        self._hist = deque()                            
        self._t_bloq = 0.0
        self._t_bloq_op = 0.0
        self._ult = None

    def reiniciar(self):
        self._hist.clear()

    def _pose_de_la_ventana(self):
        poses = [p for _, _, _, p in self._hist if p is not None]
        if not poses:
            return None
        pose, n = Counter(poses).most_common(1)[0]
        return pose if n / len(self._hist) >= self.pose_min else None

    def actualizar(self, mano, t):
        if mano is None:
            self._hist.clear()
            self.pose = None
            self.desplazamiento = (0.0, 0.0)
            return None
        kp = mano["kp"]
        cx, cy = centro_palma(kp)
        self.pose = clasificar_pose(mano, self.ext, self.dob, self.pellizco)
        self._hist.append((t, float(cx), float(cy), self.pose))
        while self._hist and t - self._hist[0][0] > self.ventana:
            self._hist.popleft()
        if len(self._hist) < 3:
            return None

        esc = escala_mano(kp)
        dx = (cx - self._hist[0][1]) / esc
        dy = (cy - self._hist[0][2]) / esc
        self.desplazamiento = (float(dx), float(dy))
        if t < self._t_bloq:
            return None
        ax, ay = abs(dx), abs(dy)
        if max(ax, ay) < self.umbral:
            return None
        if ax >= ay:
            if ax < self.razon * ay:
                return None                              
            direccion = "izquierda" if (dx > 0) != self.espejo else "derecha"
        else:
            if ay < self.razon * ax:
                return None
            direccion = "arriba" if dy < 0 else "abajo"

        if self._ult and direccion == CONTRARIA[self._ult] and t < self._t_bloq_op:
            self._hist.clear()                          
            return None
        evento = {"pose": self._pose_de_la_ventana(), "direccion": direccion,
                  "desplazamiento": float(max(ax, ay))}
        self._t_bloq, self._t_bloq_op, self._ult = t + self.espera, t + self.bloqueo_op, direccion
        self._hist.clear()
        return evento
