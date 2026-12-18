"""Video jam analog sintetis di samping kode waktu, dengan laju yang diketahui."""
import argparse
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from beacon.codec import CODE_PERIOD_MS  # noqa: E402
from beacon.image import render_beacon  # noqa: E402

WIDTH, HEIGHT = 1280, 720
CENTER, RADIUS = (380, 360), 250
BEACON_ORIGIN, BEACON_UNIT_PX = (850, 180), 18
FOCAL_PX = 1500
SUBPIXEL_BITS = 6


@dataclass(frozen=True)
class WatchParams:
    rate_s_per_day: float = 0
    offset_s: float = 0  # selisih jam terhadap acuan pada start_unix
    start_unix: float = 1_797_500_000.0
    duration_s: float = 60
    fps: float = 15
    beats_per_s: float = 8  # 0 = jarum bergerak mulus
    tilt_deg: float = 0
    noise_sigma: float = 0
    blur_px: int = 0
    exposure_s: float = 0.01
    media_speed: float = 1.0  # 8 = satu detik nyata menjadi 8 detik video
    beacon: bool = True
    dark_dial: bool = False
    shift_px: int = 0  # geser kamera selama moved_during
    turn_deg: float = 0  # putar kamera selama moved_during
    moved_during: tuple[float, float] = (0.5, 1.0)  # pecahan durasi rekaman
    minute_hand: float = 0.78  # panjang jarum menit, pecahan radius
    slim_indices: bool = False
    utc_offset_s: float = 0  # zona waktu yang disetel di jam; aplikasi menganggapnya zona laptop


def local_utc_offset(unix_s) -> float:
    return float(time.localtime(unix_s).tm_gmtoff)


def watch_seconds(t, p: WatchParams) -> float:
    """Waktu Unix yang ditunjukkan jam saat waktu acuan t."""
    shown = t + p.offset_s + p.rate_s_per_day * (t - p.start_unix) / 86400
    if p.beats_per_s:
        shown = np.floor(shown * p.beats_per_s) / p.beats_per_s
    return float(shown)


def true_dial(p: WatchParams):
    cx, cy = cv2.perspectiveTransform(np.float32([[CENTER]]), _tilt_matrix(p.tilt_deg))[0, 0]
    return float(cx), float(cy), float(RADIUS)


def render_frame(t, p: WatchParams) -> np.ndarray:
    image = _face(p.dark_dial, p.slim_indices).copy()
    ink = (235, 235, 235) if p.dark_dial else (25, 25, 25)
    shown = watch_seconds(t, p) + p.utc_offset_s
    _hand(image, shown / 120, -0.1, 0.5, 14, ink)  # jarum jam: 360 derajat per 12 jam
    _hand(image, shown / 10, -0.1, p.minute_hand, 9, ink)
    _hand(image, shown * 6, -0.22, 0.88, 3, (40, 40, 220))
    cv2.circle(image, CENTER, 9, ink, -1, cv2.LINE_AA)

    if p.beacon:
        code = _exposed_code(t, p.exposure_s)
        x, y = BEACON_ORIGIN
        image[y:y + code.shape[0], x:x + code.shape[1]] = code[..., None]

    if p.tilt_deg:
        image = cv2.warpPerspective(image, _tilt_matrix(p.tilt_deg), (WIDTH, HEIGHT),
                                    borderMode=cv2.BORDER_REPLICATE)
    if p.moved_during[0] <= (t - p.start_unix) / p.duration_s < p.moved_during[1]:
        if p.shift_px:
            image = np.roll(image, p.shift_px, axis=1)
        if p.turn_deg:
            turn = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), p.turn_deg, 1)
            image = cv2.warpAffine(image, turn, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    if p.blur_px:
        image = cv2.GaussianBlur(image, (2 * p.blur_px + 1,) * 2, 0)
    if p.noise_sigma:
        noise = cv2.randn(np.empty(image.shape[:2], np.int16), 0, p.noise_sigma)
        image = cv2.add(image, cv2.merge([noise] * 3), dtype=cv2.CV_8U)
    return image


def write_video(path, p: WatchParams) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.setRNGSeed(0)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), p.fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"Tidak bisa menulis video ke {path}")
    real_fps = p.fps * p.media_speed
    for i in range(round(p.duration_s * real_fps)):
        writer.write(render_frame(p.start_unix + i / real_fps, p))
    writer.release()
    return path


@lru_cache(maxsize=4)
def _face(dark, slim):
    image = np.full((HEIGHT, WIDTH, 3), (95, 110, 120), np.uint8)
    dial, ink = ((35, 30, 30), (235, 235, 235)) if dark else ((240, 240, 235), (25, 25, 25))
    cv2.circle(image, CENTER, RADIUS + 22, (170, 170, 175), -1, cv2.LINE_AA)
    cv2.circle(image, CENTER, RADIUS, dial, -1, cv2.LINE_AA)
    for minute in range(60):
        hour = minute % 5 == 0
        _hand(image, minute * 6, 0.8 if hour else 0.9, 0.95, (3 if slim else 8) if hour else 2, ink)
    return image


def _hand(image, angle_deg, start, stop, thickness, color):
    """Garis radial; start dan stop adalah pecahan radius dial, negatif = ekor."""
    angle = np.radians(angle_deg % 360)
    direction = np.array([np.sin(angle), -np.cos(angle)])
    ends = [np.array(CENTER) + direction * RADIUS * k for k in (start, stop)]
    points = [tuple(int(v) for v in np.round(e * 2**SUBPIXEL_BITS)) for e in ends]
    cv2.line(image, *points, color, thickness, cv2.LINE_AA, SUBPIXEL_BITS)


def _exposed_code(t, exposure_s):
    def shown_at(seconds):
        ms = int(seconds * 1000 + 1e-3) // CODE_PERIOD_MS * CODE_PERIOD_MS
        return _code(ms)

    first, last = shown_at(t), shown_at(t + exposure_s)
    return first if first is last else cv2.addWeighted(first, 0.5, last, 0.5, 0)


@lru_cache(maxsize=4)
def _code(unix_ms):
    return render_beacon(unix_ms, BEACON_UNIT_PX)


@lru_cache(maxsize=8)
def _tilt_matrix(tilt_deg):
    """Homografi kamera yang diputar mengelilingi sumbu vertikal citra."""
    a = np.radians(tilt_deg)
    to_plane = np.array([[1, 0, -WIDTH / 2], [0, 1, -HEIGHT / 2], [0, 0, FOCAL_PX]], float)
    rotate = np.array([
        [np.cos(a), 0, 0],
        [0, 1, 0],
        [np.sin(a) / FOCAL_PX, 0, 1 / FOCAL_PX],
    ])
    to_image = np.array([[1, 0, WIDTH / 2], [0, 1, HEIGHT / 2], [0, 0, 1]], float)
    return to_image @ rotate @ to_plane


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--rate", type=float, default=5, help="laju jam (s/d)")
    parser.add_argument("--offset", type=float, default=10, help="selisih awal (detik)")
    parser.add_argument("--after-hours", type=float, default=0,
                        help="rekam sekian jam setelah sesi pertama")
    parser.add_argument("--duration", type=float, default=60)
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--tilt", type=float, default=5)
    parser.add_argument("--noise", type=float, default=4)
    parser.add_argument("--no-beacon", action="store_true")
    parser.add_argument("--utc-offset", type=float, default=None,
                        help="zona waktu jam dalam jam, mis. 7 untuk WIB (bawaan: zona laptop)")
    args = parser.parse_args()
    start = WatchParams.start_unix + args.after_hours * 3600
    utc_offset_s = local_utc_offset(start) if args.utc_offset is None else args.utc_offset * 3600
    params = WatchParams(
        rate_s_per_day=args.rate,
        offset_s=args.offset + args.rate * args.after_hours / 24,
        start_unix=start, utc_offset_s=utc_offset_s,
        duration_s=args.duration, fps=args.fps, tilt_deg=args.tilt,
        noise_sigma=args.noise, blur_px=1, beacon=not args.no_beacon,
    )
    print(write_video(args.out, params))


if __name__ == "__main__":
    main()
