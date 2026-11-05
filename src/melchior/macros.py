"""Tabla gesto -> macro. Cada macro es un dict con un campo "tipo" (ver ACCIONES)."""
import json
import os
import subprocess
import time
import webbrowser


def _pyautogui():
    import pyautogui  # import perezoso: solo se necesita al ejecutar acciones
    return pyautogui


def atajo(m):
    _pyautogui().hotkey(*m["teclas"])


def tecla(m):
    _pyautogui().press(m["tecla"])


def abrir_app(m):
    ruta = m["ruta"]
    try:
        os.startfile(ruta)  # solo Windows
    except (AttributeError, OSError):
        subprocess.Popen([ruta])


def abrir_url(m):
    webbrowser.open(m["url"])


def esperar(m):
    time.sleep(m["seg"])


def brillo(m):
    import screen_brightness_control as sbc  # opcional
    actual = sbc.get_brightness()[0]
    sbc.set_brightness(max(0, min(100, actual + m["delta"])))


def apagar(m):
    # La confirmación en dos pasos la gestiona el despachador antes de llamar aquí.
    subprocess.Popen(["shutdown", "/s", "/t", str(m.get("segundos", 30))])


def secuencia(m):
    for paso in m["pasos"]:
        ejecutar(paso)


ACCIONES = {
    "atajo": atajo, "tecla": tecla, "abrir_app": abrir_app, "abrir_url": abrir_url,
    "esperar": esperar, "brillo": brillo, "apagar": apagar, "secuencia": secuencia,
}


def cargar_macros(ruta="macros.json"):
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    return {k: v for k, v in datos.items() if not k.startswith("_")}


def ejecutar(macro: dict):
    ACCIONES[macro["tipo"]](macro)
