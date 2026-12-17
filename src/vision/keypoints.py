"""Model keypoint jam (YOLO-pose, file ONNX) untuk menemukan dial, arah 12, dan jarum jam/menit.

Model ini opsional. Tanpa file model, aplikasi memakai deteksi klasik seperti sebelumnya.
Pelacakan jarum detik tetap memakai metode klasik di hands.py, karena lebih teliti.
"""
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from math import atan2, degrees, hypot
from pathlib import Path

import cv2
import numpy as np

from vision.dial import UNKNOWN_TWELVE_SIGMA_DEG, Dial, _refine, snap_twelve

KEYPOINTS = ("center", "twelve", "hour", "minute", "second")
TWELVE_RADIUS = 0.9  # sama dengan ai/synth.py
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "models" / "watch_keypoints.onnx"
ENV_PATH = "WATCH_KEYPOINT_MODEL"
MIN_SCORE = 0.4
MIN_KEYPOINT_CONF = 0.5
NMS_IOU = 0.5
HALF_DAY_S = 12 * 3600
MAX_COARSE_RESIDUAL_S = 20.0  # bacaan jarum menit harus dekat kelipatan menit dari bacaan halus
MIN_COARSE_READINGS = 3


@dataclass(frozen=True)
class WatchKeypoints:
    box: np.ndarray  # x0, y0, x1, y1 piksel
    score: float
    points: np.ndarray  # 5x2 piksel, urutan KEYPOINTS
    conf: np.ndarray  # 5

    def point(self, name, min_conf=MIN_KEYPOINT_CONF):
        i = KEYPOINTS.index(name)
        return self.points[i] if self.conf[i] >= min_conf else None


class KeypointModel:
    def __init__(self, path, imgsz=None):
        self.path = Path(path)
        self.net = cv2.dnn.readNetFromONNX(str(self.path))
        self.imgsz = imgsz or _input_size(self.path)

    def predict(self, image) -> list[WatchKeypoints]:
        blob, scale, pad = letterbox(image, self.imgsz)
        self.net.setInput(blob)
        output = self.net.forward()
        return decode(output, scale, pad)


def load_model(path=None) -> KeypointModel | None:
    """Model dari argumen, variabel lingkungan WATCH_KEYPOINT_MODEL, atau models/."""
    path = Path(path or os.environ.get(ENV_PATH) or DEFAULT_PATH)
    return _cached(str(path.resolve())) if path.is_file() else None


@lru_cache(maxsize=2)
def _cached(path):
    return KeypointModel(path)


def letterbox(image, size):
    """Perkecil tanpa mengubah rasio, lalu tambah bingkai abu-abu seperti saat pelatihan."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = round(h * scale), round(w * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)
    return blob, scale, (left, top)


def decode(output, scale, pad, min_score=MIN_SCORE) -> list[WatchKeypoints]:
    """Keluaran YOLO-pose (1, 5 + 3k, N): cx, cy, w, h, skor, lalu x, y, conf per keypoint."""
    rows = np.asarray(output)[0].T
    rows = rows[rows[:, 4] >= min_score]
    if not len(rows):
        return []
    left, top = pad
    cx, cy, w, h = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    boxes = np.column_stack([cx - w / 2, cy - h / 2, w, h])
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), rows[:, 4].tolist(), min_score, NMS_IOU)
    found = []
    for i in np.ravel(keep):
        x, y, bw, bh = boxes[i]
        box = (np.array([x, y, x + bw, y + bh]) - [left, top, left, top]) / scale
        kpts = rows[i, 5:].reshape(-1, 3)
        points = (kpts[:, :2] - [left, top]) / scale
        found.append(WatchKeypoints(box, float(rows[i, 4]), points, kpts[:, 2].copy()))
    return sorted(found, key=lambda k: -k.score)


def dial_from_keypoints(kp: WatchKeypoints, gray) -> Dial | None:
    """Pusat dan arah 12 dari model, lalu tepi dial dan indeks dicocokkan secara klasik."""
    center = kp.point("center")
    if center is None:
        return None
    cx, cy = map(float, center)
    twelve = kp.point("twelve")
    if twelve is not None:
        r = hypot(twelve[0] - cx, twelve[1] - cy) / TWELVE_RADIUS
        theta12 = degrees(atan2(twelve[0] - cx, cy - twelve[1]))
    else:
        r = 0.85 * min(kp.box[2] - kp.box[0], kp.box[3] - kp.box[1]) / 2
        theta12 = 0.0
    if r < 20:
        return None
    cx, cy, r = _refine(gray, cx, cy, r)
    return snap_twelve(gray, Dial(cx, cy, r, theta12, UNKNOWN_TWELVE_SIGMA_DEG))


def hand_angle(kp: WatchKeypoints, name, theta12_deg) -> float | None:
    """Sudut jarum searah jarum jam dari angka 12, derajat."""
    center, tip = kp.point("center"), kp.point(name)
    if center is None or tip is None:
        return None
    angle = degrees(atan2(tip[0] - center[0], center[1] - tip[1]))
    return (angle - theta12_deg) % 360


def read_time12(kp: WatchKeypoints, theta12_deg) -> float | None:
    """Waktu yang ditunjukkan jarum jam dan menit, detik sejak pukul 12.00."""
    hour, minute = hand_angle(kp, "hour", theta12_deg), hand_angle(kp, "minute", theta12_deg)
    if hour is None or minute is None:
        return None
    seconds_in_hour = minute / 6 * 60
    whole_hours = round(hour / 30 - seconds_in_hour / 3600) % 12
    return whole_hours * 3600 + seconds_in_hour


def coarse_offset(readings, t_ref, utc_offset_s) -> float | None:
    """Selisih jam terhadap waktu lokal, dalam rentang +-6 jam, dari beberapa frame."""
    diffs = [(watch - (t + utc_offset_s)) % HALF_DAY_S
             for watch, t in zip(readings, t_ref) if watch is not None]
    if len(diffs) < MIN_COARSE_READINGS:
        return None
    phase = np.exp(2j * np.pi * np.asarray(diffs) / HALF_DAY_S)
    center = np.angle(np.mean(phase)) * HALF_DAY_S / (2 * np.pi)
    spread = (np.asarray(diffs) - center + HALF_DAY_S / 2) % HALF_DAY_S - HALF_DAY_S / 2
    return float(center + np.median(spread))


def full_offset(fine_s, coarse_s) -> float | None:
    """Gabungkan selisih halus (+-30 detik, jarum detik) dengan selisih kasar (jarum menit)."""
    if coarse_s is None:
        return None
    full = fine_s + 60 * round((coarse_s - fine_s) / 60)
    return float(full) if abs(full - coarse_s) <= MAX_COARSE_RESIDUAL_S else None


def utc_offset(unix_s) -> float:
    """Zona waktu laptop, karena jam tangan menunjukkan waktu lokal."""
    return float(time.localtime(unix_s).tm_gmtoff)


def _input_size(path):
    """Ukuran masukan dari metadata ekspor Ultralytics, tanpa perlu paket onnx."""
    found = re.search(rb"imgsz.{0,8}?\[(\d+), (\d+)\]", Path(path).read_bytes(), re.S)
    return int(found.group(1)) if found else 640
