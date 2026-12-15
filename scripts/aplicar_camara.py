
import re
import shutil
from pathlib import Path

PATRON = re.compile(
    r'cap = cv2\.VideoCapture\(cfg\["camara"\]\["indice"\]\)\n'
    r'(?:cap\.set\(cv2\.CAP_PROP_FRAME_WIDTH, cfg\["camara"\]\["ancho"\]\)\n)?'
    r'(?:cap\.set\(cv2\.CAP_PROP_FRAME_HEIGHT, cfg\["camara"\]\["alto"\]\)\n)?')
IMPORT = "from melchior.camara import abrir_camara"


def parchear(texto):

    if "abrir_camara" in texto:
        return texto, "ya usa abrir_camara"
    if not PATRON.search(texto):
        return texto, "no tiene el bloque de la cámara"
    nuevo = PATRON.sub("cap = abrir_camara(cfg)\n", texto, count=1)
    lineas = nuevo.split("\n")
    for i, linea in enumerate(lineas):
        if linea.startswith("from melchior."):
            sufijo = "  # noqa: E402" if "noqa" in linea else ""
            lineas.insert(i, IMPORT + sufijo)
            return "\n".join(lineas), "actualizado"
    return texto, "no encontré dónde poner el import"


if __name__ == "__main__":
    for ruta in sorted(Path("scripts").glob("*.py")):
        if ruta.name in ("aplicar_camara.py", "medir_fps.py"):
            continue
        texto = ruta.read_text(encoding="utf-8")
        nuevo, estado = parchear(texto)
        if estado == "actualizado":
            shutil.copy(ruta, str(ruta) + ".bak")
            ruta.write_text(nuevo, encoding="utf-8")
        print(f"{ruta.name:24} {estado}")
