
from .confirmacion import Confirmacion
from .deslizar import DetectorDeslizar
from .estaticas import DetectorPoseEstatica
from .macros import resolver

POSES_DESLIZAR = ("abierta", "paz", "tres", "pellizco")
DIRECCIONES = ("izquierda", "derecha", "arriba", "abajo")
POSES_REGLAS = ("shaka", "cuernos")


def gestos_posibles(etiquetas):
    desliza = {f"{p}_{d}" for p in POSES_DESLIZAR for d in DIRECCIONES}
    return set(etiquetas) | set(POSES_REGLAS) | desliza


class Motor:
    def __init__(self, cfg, macros):
        self.macros = macros
        self._ahora = 0.0
        self.gesto_armado = cfg["gestos"]["gesto_armado"]
        self.seg_armado = cfg["gestos"]["segundos_armado"]
        rec = cfg["reconocimiento"]
        self.n_consecutivas = rec["predicciones_consecutivas"]
        self.cooldown = rec["cooldown_segundos"]
        cc = cfg.get("confirmacion", {})
        self.conf = Confirmacion(cc.get("gesto", "pulgar"), cc.get("segundos_mantener", 2.0),
                                 cc.get("segundos_limite", 6.0))
        ds = cfg.get("deslizar", {})
        self.deslizar = DetectorDeslizar(ds)
        self.estaticas = DetectorPoseEstatica(cfg.get("poses_estaticas", {}))
        self.mov_umbral = cfg.get("poses_estaticas", {}).get("movimiento_maximo", 0.6)   # tamaños de mano
        self.t_supresion_tras_deslizar = ds.get("supresion", 0.5)

        self.armado_hasta = 0.0
        self.gesto_visible = None
        self.moviendo = False
        self._gesto_actual, self._consecutivas = None, 0
        self._disparado = None
        self._ultimo_por_gesto = {}
        self._t_aviso = -1e9
        self._t_supresion = 0.0

    @property
    def armado(self):
        return self._ahora < self.armado_hasta
    def _macro(self, nombre):
        m = self.macros.get(nombre)
        if m is None:
            return None
        try:
            return resolver(m)
        except KeyError:
            return None

    def _bloqueado(self, nombre, t, eventos):
        if t - self._t_aviso > 2.0:
            self._t_aviso = t
            eventos.append(("bloqueado", nombre))

    def _ejecutar(self, nombre, macro, t, eventos):
        self.armado_hasta = t + self.seg_armado
        if macro.get("requiere_confirmacion"):
            self.conf.iniciar(nombre, macro, t)
            eventos.append(("confirmar", nombre, macro))
        else:
            eventos.append(("accion", nombre, macro))

    def actualizar(self, mano, gesto_modelo, t, prediccion_nueva=True):
        self._ahora = t
        eventos = []

        ev_d = self.deslizar.actualizar(mano, t)
        dx, dy = self.deslizar.desplazamiento
        self.moviendo = mano is not None and max(abs(dx), abs(dy)) > self.mov_umbral
        suprimir = self.moviendo or t < self._t_supresion

        gesto = self.estaticas.actualizar(mano, suprimir, t)
        if gesto is None and mano is not None and gesto_modelo is not None:
            if gesto_modelo == self.gesto_armado or not suprimir:
                gesto = gesto_modelo
        self.gesto_visible = gesto

        if ev_d is not None:
            self._t_supresion = t + self.t_supresion_tras_deslizar
            if ev_d["pose"] and not self.conf.pendiente:
                nombre = f"{ev_d['pose']}_{ev_d['direccion']}"
                macro = self._macro(nombre)
                eventos.append(("deslizamiento", nombre, macro is not None))
                if macro is not None:
                    if t < self.armado_hasta:
                        self._ejecutar(nombre, macro, t, eventos)
                    else:
                        self._bloqueado(nombre, t, eventos)

        if mano is None:
            self._gesto_actual, self._consecutivas = None, 0
        elif prediccion_nueva:
            if gesto != self._disparado:
                self._disparado = None
            if gesto and gesto == self._gesto_actual:
                self._consecutivas += 1
            else:
                self._consecutivas = 1 if gesto else 0
            self._gesto_actual = gesto

            if gesto and self._consecutivas >= self.n_consecutivas and not self.conf.pendiente:
                if gesto == self.gesto_armado:
                    if t >= self.armado_hasta:
                        eventos.append(("armado",))
                    self.armado_hasta = t + self.seg_armado
                    self._consecutivas = 0
                else:
                    macro = self._macro(gesto)
                    if macro is not None:
                        if t >= self.armado_hasta:
                            self._bloqueado(gesto, t, eventos)
                        elif (t - self._ultimo_por_gesto.get(gesto, 0.0) >= macro.get("cooldown", self.cooldown)
                              and not (self._disparado == gesto and not macro.get("repetir", True))):
                            self._ultimo_por_gesto[gesto] = t
                            self._disparado = gesto
                            self._consecutivas = 0
                            self._ejecutar(gesto, macro, t, eventos)

        r = self.conf.actualizar(self.gesto_visible, t)
        if r:
            if r[0] == "confirmado":
                self.armado_hasta = t + self.seg_armado
                self._disparado, self._consecutivas = self.conf.gesto, 0
                eventos.append(("confirmado", r[1], r[2]))
            else:
                eventos.append(("cancelado", r[1]))
        return eventos
