
import json
import os
import platform
import shutil
import subprocess
import time
import webbrowser

from . import teclado

ES_WINDOWS = platform.system() == "Windows"
_catalogo = None


def atajo(m):
    teclado.obtener().atajo(m["teclas"])


def tecla(m):
    teclado.obtener().atajo([m["tecla"]])


def scroll(m):
    teclado.obtener().desplazar(m.get("pasos", 3))


def abrir_app(m):
    ruta = m["ruta"]
    if ES_WINDOWS:
        os.startfile(ruta)
    else:
        subprocess.Popen([ruta] if shutil.which(ruta) else ["xdg-open", ruta])


def abrir_url(m):
    webbrowser.open(m["url"])


def esperar(m):
    time.sleep(m["seg"])


def brillo(m):
    delta = m["delta"]
    if ES_WINDOWS:
        import screen_brightness_control as sbc  
        actual = sbc.get_brightness()[0]
        sbc.set_brightness(max(0, min(100, actual + delta)))
    else:
        subprocess.Popen(["brightnessctl", "set", f"{abs(delta)}%{'+' if delta > 0 else '-'}"])


def comando(m):
    subprocess.Popen(m["cmd"])


def apagar(m):
    if m.get("cmd"):
        subprocess.Popen(m["cmd"])
    elif ES_WINDOWS:
        subprocess.Popen(["shutdown", "/s", "/t", str(int(m.get("segundos", 10)))])
    else:
        subprocess.Popen(["systemctl", "poweroff"])


def secuencia(m):
    for paso in m["pasos"]:
        ejecutar(paso)


ACCIONES = {
    "atajo": atajo, "tecla": tecla, "scroll": scroll, "abrir_app": abrir_app, "abrir_url": abrir_url,
    "esperar": esperar, "brillo": brillo, "comando": comando, "apagar": apagar, "secuencia": secuencia,
}


def _sin_comentarios(datos):
    return {k: v for k, v in datos.items() if not k.startswith("_")}


def cargar_macros(ruta="macros.json"):
    with open(ruta, encoding="utf-8") as f:
        return _sin_comentarios(json.load(f))


def cargar_catalogo(ruta="acciones.json"):
    global _catalogo
    with open(ruta, encoding="utf-8") as f:
        _catalogo = _sin_comentarios(json.load(f))
    return _catalogo


def resolver(macro: dict) -> dict:
    if macro.get("tipo") != "accion":
        return macro
    if _catalogo is None:
        cargar_catalogo()
    base = _catalogo[macro["nombre"]]
    extra = {k: v for k, v in macro.items() if k not in ("tipo", "nombre")}
    return {**base, **extra}


def ejecutar(macro: dict):
    macro = resolver(macro)
    ACCIONES[macro["tipo"]](macro)
