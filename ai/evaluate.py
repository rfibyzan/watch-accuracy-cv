"""Evaluasi galat sudut model keypoint, dibandingkan dengan deteksi dial klasik.

    python -m ai.evaluate --data data/keypoints/synth --model models/watch_keypoints.onnx \
        --split val --classical --out reports/eval_synth.json

Galat sudut diukur di citra: arah pusat -> titik. 1 derajat jarum menit = 10 detik,
1 derajat jarum jam = 2 menit, 1 derajat arah 12 pada jarum detik = 0,17 detik.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vision.dial import detect_dial  # noqa: E402
from vision.keypoints import (  # noqa: E402
    KEYPOINTS, TWELVE_RADIUS, KeypointModel, WatchKeypoints, dial_from_keypoints, hand_angle,
    read_time12, refine_hand,
)

HANDS = ("hour", "minute", "second")
HALF_DAY_S = 12 * 3600


def load_labels(path, width, height) -> list[WatchKeypoints]:
    watches = []
    for line in Path(path).read_text().splitlines():
        values = [float(v) for v in line.split()]
        if len(values) < 5 + 3 * len(KEYPOINTS):
            continue
        cx, cy, w, h = values[1:5]
        box = np.array([(cx - w / 2) * width, (cy - h / 2) * height,
                        (cx + w / 2) * width, (cy + h / 2) * height])
        kpts = np.array(values[5:5 + 3 * len(KEYPOINTS)]).reshape(-1, 3)
        points = kpts[:, :2] * [width, height]
        watches.append(WatchKeypoints(box, 1.0, points, (kpts[:, 2] > 0).astype(float)))
    return watches


def direction(kp: WatchKeypoints, name):
    center, tip = kp.point("center"), kp.point(name)
    if center is None or tip is None:
        return None
    return float(np.degrees(np.arctan2(tip[0] - center[0], center[1] - tip[1])))


def angle_error(a, b):
    return float(abs((a - b + 180) % 360 - 180))


def _hybrid(image, best, truth) -> dict:
    """Jalur aplikasi: dial dari model lalu dihaluskan klasik, jarum menit dirapatkan klasik."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dial = dial_from_keypoints(best, gray)
    if dial is None:
        return {}
    row = {}
    true_twelve, true_minute = direction(truth, "twelve"), direction(truth, "minute")
    if true_twelve is not None:
        row["hybrid_twelve_err_deg"] = angle_error(dial.theta12_deg, true_twelve)
    rough = hand_angle(best, "minute", dial.theta12_deg)
    if rough is not None and true_minute is not None:
        refined = refine_hand(gray, dial, rough)
        row["hybrid_minute_found"] = refined is not None
        if refined is not None:
            row["hybrid_minute_err_deg"] = angle_error(refined + dial.theta12_deg, true_minute)
    return row


def dial_radius(kp: WatchKeypoints):
    center, twelve = kp.point("center"), kp.point("twelve")
    if center is not None and twelve is not None:
        return float(np.hypot(*(twelve - center)) / TWELVE_RADIUS)
    return float(min(kp.box[2] - kp.box[0], kp.box[3] - kp.box[1]) / 2 * 0.85)


def evaluate_image(image, truth: WatchKeypoints, model=None, classical=False) -> dict:
    row = {}
    radius = dial_radius(truth)
    true_twelve = direction(truth, "twelve")
    if model is not None:
        found = model.predict(image)
        row["detected"] = bool(found)
        if found:
            gt_center = truth.point("center")
            best = min(found, key=lambda k: np.hypot(*(k.points[0] - gt_center))) \
                if gt_center is not None else found[0]
            if gt_center is not None and best.point("center") is not None:
                row["center_err_r"] = float(np.hypot(*(best.points[0] - gt_center)) / radius)
            for name in ("twelve", *HANDS):
                pred, true = direction(best, name), direction(truth, name)
                if pred is not None and true is not None:
                    row[f"{name}_err_deg"] = angle_error(pred, true)
            if true_twelve is not None:
                predicted_twelve = direction(best, "twelve") or 0.0
                got = read_time12(best, predicted_twelve)
                want = read_time12(truth, true_twelve)
                if got is not None and want is not None:
                    diff = (got - want + HALF_DAY_S / 2) % HALF_DAY_S - HALF_DAY_S / 2
                    row["time_err_min"] = float(abs(diff) / 60)
            row.update(_hybrid(image, best, truth))
    if classical:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        dial = detect_dial([gray])
        row["classical_detected"] = dial is not None
        if dial is not None and truth.point("center") is not None:
            row["classical_center_err_r"] = float(
                np.hypot(dial.cx - truth.points[0][0], dial.cy - truth.points[0][1]) / radius)
            if true_twelve is not None:
                row["classical_twelve_err_deg"] = angle_error(dial.theta12_deg, true_twelve)
        row["twelve_near_top"] = true_twelve is not None and abs(true_twelve) <= 15
    return row


def summarize(rows) -> dict:
    summary = {"images": len(rows)}

    def stats(key, subset=None):
        values = [r[key] for r in (subset or rows) if key in r]
        if not values:
            return None
        values = np.asarray(values)
        return {"n": len(values), "median": float(np.median(values)),
                "mean": float(values.mean()), "p90": float(np.percentile(values, 90))}

    if any("detected" in r for r in rows):
        summary["detection_rate"] = float(np.mean([r.get("detected", False) for r in rows]))
        summary["center_err_r"] = stats("center_err_r")
        for name in ("twelve", *HANDS):
            summary[f"{name}_err_deg"] = stats(f"{name}_err_deg")
        summary["hybrid_twelve_err_deg"] = stats("hybrid_twelve_err_deg")
        summary["hybrid_minute_err_deg"] = stats("hybrid_minute_err_deg")
        found = [r["hybrid_minute_found"] for r in rows if "hybrid_minute_found" in r]
        if found:
            summary["hybrid_minute_found_rate"] = float(np.mean(found))
        minute = [r["hybrid_minute_err_deg"] for r in rows if "hybrid_minute_err_deg" in r]
        if minute:
            summary["hybrid_minute_within_2_deg"] = float(np.mean(np.asarray(minute) <= 2))
        times = [r["time_err_min"] for r in rows if "time_err_min" in r]
        if times:
            summary["time_within_1_min"] = float(np.mean(np.asarray(times) <= 1))
            summary["time_within_5_min"] = float(np.mean(np.asarray(times) <= 5))
    if any("classical_detected" in r for r in rows):
        top = [r for r in rows if r.get("twelve_near_top")]
        summary["classical_detection_rate"] = float(np.mean([r["classical_detected"]
                                                             for r in rows]))
        summary["classical_center_err_r"] = stats("classical_center_err_r")
        summary["classical_twelve_err_deg"] = stats("classical_twelve_err_deg")
        summary["classical_twelve_err_deg_near_top"] = stats("classical_twelve_err_deg", top)
        if any("twelve_err_deg" in r for r in top):
            summary["twelve_err_deg_near_top"] = stats("twelve_err_deg", top)
    return summary


def evaluate(data, model_path=None, split="val", classical=False, limit=None) -> dict:
    model = KeypointModel(model_path) if model_path else None
    images = sorted((Path(data) / "images" / split).glob("*"))[:limit]
    rows = []
    for path in images:
        image = cv2.imread(str(path))
        label = Path(data) / "labels" / split / f"{path.stem}.txt"
        if image is None or not label.exists():
            continue
        truths = load_labels(label, image.shape[1], image.shape[0])
        if truths:
            rows.append({"file": path.name,
                         **evaluate_image(image, truths[0], model, classical)})
    return {"summary": summarize(rows), "rows": rows}


def markdown(summary) -> str:
    lines = ["| Ukuran | n | Median | Rata-rata | P90 |", "|---|---|---|---|---|"]
    for key, value in summary.items():
        if isinstance(value, dict):
            lines.append(f"| {key} | {value['n']} | {value['median']:.2f} | "
                         f"{value['mean']:.2f} | {value['p90']:.2f} |")
    for key, value in summary.items():
        if isinstance(value, float):
            lines.append(f"| {key} | | {value:.3f} | | |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model")
    parser.add_argument("--split", default="val")
    parser.add_argument("--classical", action="store_true", help="bandingkan dengan Hough")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()
    if not (args.model or args.classical):
        parser.error("Isi --model, --classical, atau keduanya")
    result = evaluate(args.data, args.model, args.split, args.classical, args.limit)
    print(markdown(result["summary"]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
