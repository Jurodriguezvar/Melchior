
import platform

import cv2


def abrir_camara(cfg):
    c = cfg["camara"]
    if platform.system() == "Linux":
        cap = cv2.VideoCapture(c["indice"], cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(c["indice"])
    formato = str(c.get("formato", "MJPG")).upper()
    if len(formato) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*formato))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, c["ancho"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, c["alto"])
    cap.set(cv2.CAP_PROP_FPS, c.get("fps", 30))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def describir(cap):
    cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    formato = "".join(chr((cc >> (8 * i)) & 0xFF) for i in range(4))
    return (f"{formato} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
            f"(la cámara dice {cap.get(cv2.CAP_PROP_FPS):.0f} FPS)")
