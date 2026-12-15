
import argparse
from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "hand_pose" / "hand_pose.yaml"
PROJECT = ROOT / "runs" / "hand_pose"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26s-pose.pt",
                        help="Checkpoint inicial de Ultralytics")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default=None,
                        help="0 para GPU NVIDIA; cpu para CPU; omitir para autodetección")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    if not DATA.exists():
        raise SystemExit(f"No existe el YAML del dataset: {DATA}")

    model = YOLO(args.model)
    train_args = dict(
        data=str(DATA),
        task="pose",
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        patience=args.patience,
        project=str(PROJECT),
        name="melchior_hand_pose",
        pretrained=True,
        plots=True,
        save=True,
    )
    if args.device is not None:
        train_args["device"] = args.device

    model.train(**train_args)
    print("\nEntrenamiento terminado.")
    print("Revisa el mejor checkpoint en:")
    print(PROJECT / "melchior_hand_pose" / "weights" / "best.pt")


if __name__ == "__main__":
    main()
