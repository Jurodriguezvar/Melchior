
import argparse
from datetime import datetime
from pathlib import Path

import cv2
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        default="datasets/hand_pose/unannotated",
        help="Carpeta donde guardar imágenes sin anotar",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Índice de cámara; por defecto usa config.yaml",
    )
    args = parser.parse_args()

    camera_index = args.camera
    if camera_index is None:
        config_path = Path("config.yaml")
        if not config_path.exists():
            raise SystemExit("No encuentro config.yaml. Ejecuta desde la raíz de Melchior.")
        with config_path.open(encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        camera_index = int(cfg["camara"]["indice"])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara con índice {camera_index}.")

    saved = 0
    print("ESPACIO = guardar imagen | Q = salir")
    print(f"Destino: {out_dir.resolve()}")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("No se pudo leer un frame de la cámara.")
                break

            preview = frame.copy()
            cv2.putText(
                preview,
                f"YOLO HAND DATASET | guardadas: {saved} | SPACE=guardar Q=salir",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (0, 255, 255),
                2,
            )
            cv2.imshow("Melchior - captura de dataset YOLO", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = out_dir / f"hand_{stamp}.jpg"
                if cv2.imwrite(str(filename), frame):
                    saved += 1
                    print(f"[GUARDADA] {filename}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
