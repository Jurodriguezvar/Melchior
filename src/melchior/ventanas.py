from collections import deque

from .poses import (asignar_roles, centro_palma, palma_abierta, palma_al_frente, pose_paz,
                    razones_mano, tamano_mano)


class ControladorVentanas:
    def __init__(self, cfg=None, invertir_direccion=True):
        c = cfg or {}
        self.mano_mod = c.get("mano_modificador", "izquierda")
        self.t_activar = c.get("segundos_activar", 0.4)
        self.t_gracia = c.get("segundos_gracia", 0.4)
        self.t_max = c.get("segundos_maximo", 12.0)
        self.ext = c.get("umbral_extendido", 1.6)
        self.dob = c.get("umbral_doblado", 1.35)
        self.paso_mov = c.get("paso_movimiento", 1.0)       
        self.vent_mov = c.get("ventana_movimiento", 0.35)   
        self.espera_paso = c.get("espera_paso", 0.4)
        self.bloqueo_op = c.get("bloqueo_contrario", 0.6)
        self.exigir_frente = c.get("exigir_palma_al_frente", True)
        self.invertir = invertir_direccion                   

        self.alt = False
        self.info = {"mod": None, "acc": None, "palma": False, "frente": None, "paz": False}
        self._forzado = False
        self._t_palma = None
        self._t_visto = 0.0
        self._t_alt = 0.0
        self._hist = deque()
        self._t_bloq_paso = 0.0
        self._t_bloq_op = 0.0
        self._ult_dir = 0

    def actualizar(self, manos, t):
        eventos = []
        mod, acc = asignar_roles(manos, self.mano_mod)

        palma, frente = False, None
        if mod is not None:
            palma = palma_abierta(razones_mano(mod), self.ext)
            if palma and self.exigir_frente and mod["lado"] is not None:
                frente = palma_al_frente(mod["kp"], mod["lado"])
                palma = frente
        self.info.update(mod=mod, acc=acc, palma=palma, frente=frente)

        if self._forzado and not palma:
            self._forzado = False                  
        if palma and not self._forzado:
            if self._t_palma is None:
                self._t_palma = t
            self._t_visto = t
            if not self.alt and t - self._t_palma >= self.t_activar:
                self.alt, self._t_alt = True, t
                eventos.append(("alt_abajo",))
        else:
            self._t_palma = None
            if self.alt and t - self._t_visto >= self.t_gracia:
                self.alt = False
                eventos.append(("alt_arriba", "se bajó la palma"))
        if self.alt and t - self._t_alt >= self.t_max:
            self.alt, self._forzado = False, True
            eventos.append(("alt_arriba", "tiempo máximo"))

        es_paz = False
        if acc is not None and self.alt:
            es_paz = pose_paz(razones_mano(acc), self.ext, self.dob)
        self.info["paz"] = es_paz
        if not es_paz:
            self._hist.clear()
            return eventos

        tam = max(tamano_mano(acc["kp"]), 1e-6)
        x = float(centro_palma(acc["kp"])[0]) / tam
        self._hist.append((t, x))
        while self._hist and t - self._hist[0][0] > self.vent_mov:
            self._hist.popleft()
        dx = x - self._hist[0][1]
        if abs(dx) >= self.paso_mov and t >= self._t_bloq_paso:
            direccion = 1 if (dx < 0) == self.invertir else -1
            if direccion != self._ult_dir and t < self._t_bloq_op:
                self._hist.clear()                     
            else:
                self._t_bloq_paso = t + self.espera_paso
                self._t_bloq_op = t + self.bloqueo_op
                self._ult_dir = direccion
                self._hist.clear()
                eventos.append(("paso", direccion))
        return eventos
