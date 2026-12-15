
import numpy as np

from .poses import razones_mano


def razon_pulgar(mano):
    pts = mano["mundo"] if mano.get("mundo") is not None else mano["kp"]
    ancho = max(float(np.linalg.norm(pts[5] - pts[17])), 1e-6)
    return float(np.linalg.norm(pts[4] - pts[17])) / ancho


def pose_estatica(mano, ext=1.6, dob=1.35, pulgar_ext=1.4):
    r = razones_mano(mano)
    indice, medio, anular, menique = r["indice"], r["medio"], r["anular"], r["menique"]
    if razon_pulgar(mano) >= pulgar_ext and menique >= ext and max(indice, medio, anular) <= dob:
        return "shaka"
    if indice >= ext and menique >= ext and medio <= dob and anular <= dob:
        return "cuernos"
    return None


class DetectorPoseEstatica:

    def __init__(self, cfg=None):
        c = cfg or {}
        self.t_mantener = c.get("segundos_mantener", 0.5)
        self.ext = c.get("umbral_extendido", 1.6)
        self.dob = c.get("umbral_doblado", 1.35)
        self.pulgar_ext = c.get("umbral_pulgar", 1.4)
        self.instantanea = None         
        self._pose = None
        self._desde = None

    def actualizar(self, mano, bloqueada, t):
        if mano is None or bloqueada:
            self._pose = self._desde = self.instantanea = None
            return None
        pose = pose_estatica(mano, self.ext, self.dob, self.pulgar_ext)
        self.instantanea = pose
        if pose != self._pose:
            self._pose, self._desde = pose, (t if pose else None)
            return None
        if pose and t - self._desde >= self.t_mantener:
            return pose
        return None
