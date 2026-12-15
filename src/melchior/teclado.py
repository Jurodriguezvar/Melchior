import atexit
import os
import platform
import time

ALIAS = {"ctrl": "LEFTCTRL", "alt": "LEFTALT", "shift": "LEFTSHIFT", "win": "LEFTMETA",
         "super": "LEFTMETA", "enter": "ENTER", "esc": "ESC", "printscreen": "SYSRQ", "print": "SYSRQ",
         "pageup": "PAGEUP", "pagedown": "PAGEDOWN", "volumemute": "MUTE", "nexttrack": "NEXTSONG",
         "prevtrack": "PREVIOUSSONG", "brightnessup": "BRIGHTNESSUP", "brightnessdown": "BRIGHTNESSDOWN"}


class UInputTeclado:
    def __init__(self):
        from evdev import UInput, ecodes
        self._UInput = UInput
        self.e = ecodes
        teclas = [c for c in ecodes.KEY if 0 < c < 256]
        self.ui = UInput({ecodes.EV_KEY: teclas}, name="melchior-teclado")
        self.abajo = set()
        self._raton = None
        time.sleep(0.5)  

    def _codigo(self, nombre):
        n = ALIAS.get(nombre.lower(), nombre.upper())
        try:
            return getattr(self.e, "KEY_" + n)
        except AttributeError:
            raise ValueError(f"Tecla desconocida: {nombre!r}")

    def _evento(self, tecla, valor):
        self.ui.write(self.e.EV_KEY, self._codigo(tecla), valor)
        self.ui.syn()

    def bajar(self, tecla):
        self._evento(tecla, 1)
        self.abajo.add(tecla)

    def subir(self, tecla):
        self._evento(tecla, 0)
        self.abajo.discard(tecla)

    def atajo(self, teclas):
        for t in teclas:
            self.bajar(t)
            time.sleep(0.01)
        for t in reversed(teclas):
            self.subir(t)

    def desplazar(self, pasos):
        e = self.e
        if self._raton is None:
            self._raton = self._UInput(
                {e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                 e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_HWHEEL]}, name="melchior-raton")
            time.sleep(0.5)
        signo = 1 if pasos > 0 else -1
        for _ in range(abs(int(pasos))):
            self._raton.write(e.EV_REL, e.REL_WHEEL, signo)
            self._raton.syn()
            time.sleep(0.01)

    def soltar_todo(self):
        for t in list(self.abajo):
            self.subir(t)


class PyAutoGUITeclado:
    def __init__(self):
        import pyautogui
        pyautogui.PAUSE = 0
        self.p = pyautogui
        self.abajo = set()

    def bajar(self, tecla):
        self.p.keyDown(tecla)
        self.abajo.add(tecla)

    def subir(self, tecla):
        self.p.keyUp(tecla)
        self.abajo.discard(tecla)

    def atajo(self, teclas):
        self.p.hotkey(*teclas)

    def desplazar(self, pasos):
        self.p.scroll(int(pasos))

    def soltar_todo(self):
        for t in list(self.abajo):
            self.subir(t)


_instancia = None


def obtener():
    global _instancia
    if _instancia is None:
        usar_uinput = (platform.system() == "Linux"
                       and os.environ.get("MELCHIOR_TECLADO", "uinput") == "uinput")
        _instancia = UInputTeclado() if usar_uinput else PyAutoGUITeclado()
        atexit.register(_instancia.soltar_todo) 
    return _instancia
