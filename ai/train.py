"""Latih model keypoint jam (YOLO-pose) lalu ekspor ke ONNX untuk aplikasi.

    python -m ai.train --data data/keypoints/all/dataset.yaml --epochs 100 --device 0

Butuh paket ultralytics (lisensi AGPL-3.0), yang tidak masuk requirements.txt aplikasi.
Aplikasi hanya memakai file .onnx hasil ekspor lewat OpenCV.
"""
import argparse
import shutil
from pathlib import Path

DEFAULT_MODEL = "yolo11n-pose.pt"
# Citra jam tidak boleh dicerminkan: urutan angka akan terbalik dan arah putar jarum ikut terbalik.
AUGMENT = {"fliplr": 0.0, "flipud": 0.0, "degrees": 0.0, "mosaic": 1.0, "hsv_v": 0.4}


def train(data, model=DEFAULT_MODEL, epochs=100, imgsz=640, batch=16, device=None,
          project="runs/keypoints", name="watch", workers=8, patience=30, **extra):
    from ultralytics import YOLO

    net = YOLO(model)
    results = net.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                        project=project, name=name, workers=workers, patience=patience,
                        exist_ok=True, **{**AUGMENT, **extra})
    return Path(results.save_dir) / "weights" / "best.pt"


def export_onnx(weights, imgsz=640, out=None) -> Path:
    """opset 12 tanpa NMS di dalam model, supaya bisa dibaca cv2.dnn."""
    from ultralytics import YOLO

    path = Path(YOLO(str(weights)).export(format="onnx", imgsz=imgsz, opset=12, simplify=True,
                                          dynamic=False))
    if out and Path(out).resolve() != path.resolve():
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        path = Path(shutil.copy(path, out))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="0 untuk GPU pertama, cpu untuk CPU")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default="watch")
    parser.add_argument("--onnx-out", default="models/watch_keypoints.onnx")
    args = parser.parse_args()
    best = train(args.data, args.model, args.epochs, args.imgsz, args.batch, args.device,
                 name=args.name, workers=args.workers)
    print("bobot terbaik:", best)
    print("onnx:", export_onnx(best, args.imgsz, args.onnx_out))


if __name__ == "__main__":
    main()
