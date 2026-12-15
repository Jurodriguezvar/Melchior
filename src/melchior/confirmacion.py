

class Confirmacion:
    def __init__(self, gesto="pulgar", segundos_mantener=2.0, segundos_limite=6.0):
        self.gesto = gesto
        self.mantener = segundos_mantener
        self.limite = segundos_limite
        self.nombre = None
        self.macro = None
        self._hasta = 0.0
        self._desde = None

    @property
    def pendiente(self):
        return self.nombre is not None

    def iniciar(self, nombre, macro, t):
        self.nombre, self.macro = nombre, macro
        self._hasta, self._desde = t + self.limite, None

    def progreso(self, t):
        mantenido = 0.0 if self._desde is None else min(1.0, (t - self._desde) / self.mantener)
        return mantenido, max(0.0, self._hasta - t)

    def actualizar(self, gesto_visible, t):
        if not self.pendiente:
            return None
        if t > self._hasta:
            self.nombre = self.macro = None
            return ("cancelado", "no se confirmó a tiempo")
        if gesto_visible == self.gesto:
            if self._desde is None:
                self._desde = t
            if t - self._desde >= self.mantener:
                nombre, macro = self.nombre, self.macro
                self.nombre = self.macro = None
                return ("confirmado", nombre, macro)
        else:
            self._desde = None
        return None
