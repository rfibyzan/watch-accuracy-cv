"""Citra jam tangan sintetis acak beserta label keypoint, untuk melatih model YOLO-pose.

Tiap citra berisi satu jam. Label: kotak jam (casing) dan lima keypoint dengan urutan
KEYPOINTS. Semua posisi dihitung dari geometri gambar, jadi labelnya pasti tepat.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

KEYPOINTS = ("center", "twelve", "hour", "minute", "second")
TWELVE_RADIUS = 0.9  # keypoint "twelve": titik pada arah angka 12, pecahan radius dial
CANVAS = 800  # kanvas jam sebelum diproyeksikan
SUBPIXEL_BITS = 4
FONTS = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX,
         cv2.FONT_HERSHEY_COMPLEX)
ROMAN = ("XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI")


@dataclass(frozen=True)
class Sample:
    image: np.ndarray  # BGR
    box: np.ndarray  # x0, y0, x1, y1 casing di citra
    keypoints: np.ndarray  # 5x3: x, y, visibility (0 = tidak ada, 2 = terlihat)
    time_s: float  # waktu yang ditunjukkan, detik sejak 12:00:00
    homography: np.ndarray  # kanvas jam -> citra


def render_sample(rng: np.random.Generator, size=640, backgrounds=()) -> Sample:
    style = _random_style(rng)
    time_s = float(rng.uniform(0, 12 * 3600))
    if not style["smooth_seconds"]:
        time_s = np.floor(time_s * style["beats"]) / style["beats"]
    watch, alpha, points = _draw_watch(rng, style, time_s)

    homography = _random_homography(rng, style["case_r"], size)
    image = _background(rng, size, backgrounds)
    shadow = cv2.warpPerspective(alpha, _shift(rng, 6, 18) @ homography, (size, size))
    image = (image * (1 - 0.45 * shadow[..., None] / 255)).astype(np.uint8)
    layer = cv2.warpPerspective(watch, homography, (size, size), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(alpha, homography, (size, size))[..., None] / 255.0
    image = (layer * mask + image * (1 - mask)).astype(np.uint8)
    image = _camera_effects(rng, image)

    projected = cv2.perspectiveTransform(points[None, :, :2], homography)[0]
    inside = np.all((projected >= 0) & (projected < size), axis=1)
    visible = np.where(inside & (points[:, 2] > 0), 2, 0)
    keypoints = np.column_stack([projected, visible]).astype(np.float32)
    keypoints[visible == 0, :2] = 0

    ring = _circle(CANVAS / 2, CANVAS / 2, style["case_r"], 72)
    outline = cv2.perspectiveTransform(ring[None], homography)[0]
    box = np.clip([*outline.min(axis=0), *outline.max(axis=0)], 0, size - 1)
    return Sample(image, np.float32(box), keypoints, time_s, homography)


def hand_angles(time_s):
    """Sudut jarum jam, menit, detik dalam derajat searah jarum jam dari angka 12."""
    return (time_s / 120) % 360, (time_s / 10) % 360, (time_s * 6) % 360


def yolo_pose_line(sample: Sample, size) -> str:
    x0, y0, x1, y1 = sample.box / size
    parts = [f"{float(v):.6f}" for v in ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)]
    for x, y, v in sample.keypoints:
        parts += [f"{float(x) / size:.6f}", f"{float(y) / size:.6f}", str(int(v))]
    return "0 " + " ".join(parts)


def write_dataset(out, count, seed=0, size=640, val_fraction=0.1, backgrounds=None) -> Path:
    """Tulis folder YOLO (images/, labels/, dataset.yaml) dan time.csv untuk evaluasi."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    pool = _load_backgrounds(backgrounds, size)
    rows = ["file,time_s"]
    for i in range(count):
        split = "val" if i < round(count * val_fraction) else "train"
        sample = render_sample(rng, size, pool)
        name = f"synth_{seed}_{i:06d}"
        for folder in ("images", "labels"):
            (out / folder / split).mkdir(parents=True, exist_ok=True)
        quality = int(rng.integers(70, 96))
        cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), sample.image,
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        (out / "labels" / split / f"{name}.txt").write_text(yolo_pose_line(sample, size) + "\n")
        rows.append(f"{split}/{name}.jpg,{sample.time_s:.3f}")
    (out / "time.csv").write_text("\n".join(rows) + "\n")
    return write_yaml(out)


def write_yaml(root) -> Path:
    root = Path(root)
    path = root / "dataset.yaml"
    path.write_text(
        f"path: {root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "kpt_shape: [5, 3]\n"
        "flip_idx: [0, 1, 2, 3, 4]\n"
        "names:\n  0: watch\n"
        f"kpt_names:\n  0: [{', '.join(KEYPOINTS)}]\n"
    )
    return path


# ---------------------------------------------------------------- gaya acak


def _random_style(rng):
    dark = rng.random() < 0.35
    if dark:
        dial = _jitter(rng, rng.choice([(30, 30, 30), (80, 40, 20), (30, 60, 25), (60, 30, 30)]))
        ink = _jitter(rng, (225, 225, 225))
    else:
        dial = _jitter(rng, rng.choice([(240, 240, 240), (200, 225, 235), (205, 205, 200),
                                        (180, 150, 120), (215, 230, 240)]))
        ink = _jitter(rng, rng.choice([(25, 25, 25), (60, 40, 30), (40, 40, 90)]))
    metal = _jitter(rng, rng.choice([(190, 190, 195), (90, 170, 210), (60, 60, 60),
                                     (150, 160, 170)]), 25)
    case_r = float(rng.uniform(300, 360))
    return {
        "dial": dial, "ink": ink, "metal": metal,
        "case_r": case_r,
        "dial_r": case_r * float(rng.uniform(0.78, 0.9)),
        "sunburst": rng.random() < 0.35,
        "indices": rng.choice(["bar", "dot", "arabic", "roman", "mixed", "none"],
                              p=[0.3, 0.12, 0.18, 0.12, 0.2, 0.08]),
        "minute_track": rng.random() < 0.6,
        "twelve_mark": rng.choice(["same", "double", "triangle"], p=[0.5, 0.25, 0.25]),
        "hand_shape": rng.choice(["line", "sword", "baton", "leaf"]),
        "lume": rng.random() < 0.4,
        "has_seconds": rng.random() < 0.93,
        "second_color": _jitter(rng, rng.choice([(40, 40, 220), (30, 30, 30), (230, 230, 230),
                                                 (40, 160, 230), (200, 80, 30)])),
        "beats": int(rng.choice([1, 6, 8, 10])),
        "smooth_seconds": rng.random() < 0.5,
        "date": rng.random() < 0.3,
        "logo": rng.random() < 0.6,
        "strap": rng.random() < 0.8,
        "strap_color": _jitter(rng, rng.choice([(30, 30, 30), (40, 70, 110), (160, 160, 165),
                                                (70, 50, 40)]), 20),
    }


def _draw_watch(rng, style, time_s):
    """Jam tegak di kanvas, angka 12 di atas. Kembalian: BGR, alpha, keypoint (5x3)."""
    c = CANVAS / 2
    image = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    alpha = np.zeros((CANVAS, CANVAS), np.uint8)
    case_r, dial_r = style["case_r"], style["dial_r"]

    if style["strap"]:
        width = case_r * float(rng.uniform(0.95, 1.25))
        corners = np.int32([[c - width / 2, 0], [c + width / 2, 0],
                            [c + width / 2, CANVAS], [c - width / 2, CANVAS]])
        cv2.fillConvexPoly(image, corners, style["strap_color"], cv2.LINE_AA)
        cv2.fillConvexPoly(alpha, corners, 255, cv2.LINE_AA)
    _disc(image, c, c, case_r, style["metal"])
    _disc(alpha, c, c, case_r, 255)
    _bezel_shading(image, c, case_r, dial_r)

    _disc(image, c, c, dial_r, style["dial"])
    if style["sunburst"]:
        _sunburst(rng, image, c, dial_r)
    ink = style["ink"]
    _indices(rng, image, style, c, dial_r, ink)
    if style["logo"]:
        text = "".join(rng.choice(list("ABCDEFGHKLMNORSTUVW"), int(rng.integers(3, 8))))
        _centered_text(image, text, c, c - dial_r * 0.42, dial_r / 600, ink,
                       FONTS[int(rng.integers(len(FONTS)))], 1)
    if style["date"]:
        x, y = c + dial_r * 0.62, c
        cv2.rectangle(image, (int(x - 22), int(y - 16)), (int(x + 22), int(y + 16)),
                      (245, 245, 245), -1)
        _centered_text(image, str(int(rng.integers(1, 32))), x, y, 0.8, (20, 20, 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 2)

    hour, minute, second = hand_angles(time_s)
    lengths = [float(rng.uniform(0.5, 0.65)), float(rng.uniform(0.78, 0.92)),
               float(rng.uniform(0.85, 0.97))]
    widths = dial_r * np.array([rng.uniform(0.035, 0.07), rng.uniform(0.025, 0.05),
                                rng.uniform(0.006, 0.012)])
    shadow_offset = rng.uniform(2, 7, 2)
    hands = [(hour, lengths[0], widths[0], ink), (minute, lengths[1], widths[1], ink)]
    if style["has_seconds"]:
        hands.append((second, lengths[2], widths[2], style["second_color"]))
    for angle, length, width, color in hands:  # bayangan dulu, lalu jarumnya
        _hand(image, style, angle, length * dial_r, width, _darker(style["dial"]),
              shadow_offset, lume=False)
    for angle, length, width, color in hands:
        _hand(image, style, angle, length * dial_r, width, color, (0, 0),
              lume=style["lume"] and width > widths[2])
    _disc(image, c, c, widths[0] * 0.9, _darker(ink) if np.mean(ink) > 128 else ink)

    points = np.zeros((5, 3), np.float32)
    points[0] = c, c, 2
    points[1] = (*_polar(c, 0, TWELVE_RADIUS * dial_r), 2)
    for k, (angle, length) in enumerate(zip((hour, minute, second), lengths)):
        if k < 2 or style["has_seconds"]:
            points[2 + k] = (*_polar(c, angle, length * dial_r), 2)
    return image, alpha, points


def _indices(rng, image, style, c, r, ink):
    kind = style["indices"]
    if style["minute_track"]:
        for minute in range(60):
            if minute % 5:
                _radial(image, c, minute * 6, 0.93 * r, 0.98 * r, max(1, r / 300), ink)
    if kind == "none":
        return
    font = FONTS[int(rng.integers(len(FONTS)))]
    bar = r * float(rng.uniform(0.012, 0.03))
    for hour in range(12):
        angle = hour * 30
        own = kind if kind != "mixed" else ("arabic" if hour % 3 == 0 else "bar")
        if hour == 0 and style["twelve_mark"] == "double" and own in ("bar", "dot"):
            for side in (-2.2, 2.2):
                _radial(image, c, side, 0.78 * r, 0.93 * r, bar, ink)
        elif hour == 0 and style["twelve_mark"] == "triangle" and own in ("bar", "dot"):
            tip, left, right = _polar(c, 0, 0.78 * r), _polar(c, -4, 0.94 * r), _polar(c, 4, 0.94 * r)
            cv2.fillConvexPoly(image, np.int32([tip, left, right]), ink, cv2.LINE_AA)
        elif own == "bar":
            _radial(image, c, angle, 0.78 * r, 0.93 * r, bar, ink)
        elif own == "dot":
            _disc(image, *_polar(c, angle, 0.86 * r), r * 0.035, ink)
        else:
            text = str(hour or 12) if own == "arabic" else ROMAN[hour]
            x, y = _polar(c, angle, 0.78 * r)
            _centered_text(image, text, x, y, r / 330, ink, font, max(2, int(r / 110)))


def _hand(image, style, angle, length, width, color, offset, lume):
    c = CANVAS / 2
    ox, oy = offset
    tail = -0.18 * length if width < 0.02 * style["dial_r"] else -0.08 * length
    shape = style["hand_shape"]
    if width < 0.02 * style["dial_r"] or shape == "line":
        _radial(image, c, angle, tail, length, width, color, (ox, oy))
        if width < 0.02 * style["dial_r"]:  # pemberat ekor jarum detik
            _disc(image, *(np.add(_polar(c, angle, tail), (ox, oy))), width * 2.5, color)
        return
    if shape == "baton":
        _radial(image, c, angle, tail, length, width, color, (ox, oy))
        if lume:
            _radial(image, c, angle, 0.3 * length, 0.92 * length, width * 0.5, (200, 240, 220),
                    (ox, oy))
        return
    belly = {"sword": 0.25, "leaf": 0.5}[shape]
    outline = [_polar(c, angle, tail), _side(c, angle, belly * length, width),
               _polar(c, angle, length), _side(c, angle, belly * length, -width)]
    pts = np.float32(outline) + (ox, oy)
    cv2.fillConvexPoly(image, np.int32(np.round(pts * 2**SUBPIXEL_BITS)), color, cv2.LINE_AA,
                       SUBPIXEL_BITS)
    if lume:
        inner = [_polar(c, angle, 0.35 * length), _side(c, angle, 0.5 * length, width * 0.45),
                 _polar(c, angle, 0.85 * length), _side(c, angle, 0.5 * length, -width * 0.45)]
        cv2.fillConvexPoly(image, np.int32(np.round(np.float32(inner) * 2**SUBPIXEL_BITS)),
                           (200, 240, 220), cv2.LINE_AA, SUBPIXEL_BITS)


def _bezel_shading(image, c, case_r, dial_r):
    """Gradasi gelap-terang pada casing supaya tampak logam."""
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
    dist = np.hypot(xx - c, yy - c)
    ring = (dist <= case_r) & (dist > dial_r)
    light = 0.75 + 0.35 * np.cos(np.arctan2(yy - c, xx - c) + 2.3)
    image[ring] = np.clip(image[ring] * light[ring][:, None], 0, 255)


def _sunburst(rng, image, c, r):
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS]
    inside = np.hypot(xx - c, yy - c) < r
    phase = np.arctan2(yy - c, xx - c) + rng.uniform(0, np.pi)
    light = 0.85 + 0.2 * np.cos(2 * phase)
    image[inside] = np.clip(image[inside] * light[inside][:, None], 0, 255)


# ---------------------------------------------------------------- kamera dan latar


def _random_homography(rng, case_r, size):
    """Putar, skala, geser, lalu miringkan kamera (tilt) hingga sekitar 35 derajat."""
    rotation = rng.uniform(-35, 35) if rng.random() < 0.7 else rng.uniform(-180, 180)
    fill = rng.uniform(0.35, 0.95)  # diameter casing terhadap sisi citra
    scale = fill * size / (2 * case_r)
    center = np.array([size / 2, size / 2]) + rng.uniform(-0.2, 0.2, 2) * size
    a = np.radians(rotation)
    rotate = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    to_origin = np.array([[1, 0, -CANVAS / 2], [0, 1, -CANVAS / 2], [0, 0, 1]], float)
    tilt = np.radians(rng.uniform(0, 35))
    direction = rng.uniform(0, 2 * np.pi)
    focal = 2.5 * CANVAS
    # Bidang jam diputar mengelilingi sumbu di bidangnya, lalu diproyeksikan dari jarak focal.
    axis = np.array([np.cos(direction), np.sin(direction), 0])
    turn, _ = cv2.Rodrigues(axis * tilt)
    project = np.array([[focal, 0, 0], [0, focal, 0], [0, 0, 1]], float)
    plane = np.array([[1, 0, 0], [0, 1, 0], [0, 0, focal]], float)
    perspective = project @ np.column_stack([turn[:, 0], turn[:, 1], [0, 0, 1]]) @ plane
    perspective /= perspective[2, 2]
    place = np.array([[scale, 0, center[0]], [0, scale, center[1]], [0, 0, 1]])
    matrix = place @ perspective @ rotate @ to_origin
    return matrix / matrix[2, 2]


def _shift(rng, low, high):
    dx, dy = rng.uniform(low, high, 2) * rng.choice([-1, 1], 2)
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)


def _background(rng, size, pool):
    if pool and rng.random() < 0.7:
        image = pool[int(rng.integers(len(pool)))].copy()
        if rng.random() < 0.5:
            image = image[:, ::-1].copy()
        return image
    base = rng.uniform(30, 230, 3)
    gradient = np.linspace(-1, 1, size)
    gx, gy = np.meshgrid(gradient, gradient)
    slope = rng.uniform(-50, 50, 2)
    image = base + (slope[0] * gx + slope[1] * gy)[..., None]
    texture = rng.normal(0, 25, (16, 16, 1)) + rng.normal(0, 6, (16, 16, 3))
    noise = cv2.resize(texture, (size, size), interpolation=cv2.INTER_CUBIC)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(0, 6))):  # benda acak di meja
        color = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            p1, p2 = rng.integers(0, size, 2), rng.integers(0, size, 2)
            cv2.rectangle(image, tuple(int(v) for v in p1), tuple(int(v) for v in p2), color, -1)
        else:
            cv2.circle(image, tuple(int(v) for v in rng.integers(0, size, 2)),
                       int(rng.integers(10, size // 4)), color, -1, cv2.LINE_AA)
    return image


def _camera_effects(rng, image):
    size = image.shape[0]
    if rng.random() < 0.6:  # pantulan kaca
        glare = np.zeros((size, size), np.float32)
        center = tuple(int(v) for v in rng.integers(0, size, 2))
        axes = tuple(int(v) for v in rng.integers(size // 12, size // 3, 2))
        cv2.ellipse(glare, center, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        glare = cv2.GaussianBlur(glare, (0, 0), size / 25) * rng.uniform(0.2, 0.7)
        image = image + (255 - image.astype(np.float32)) * glare[..., None]
    image = image.astype(np.float32) * rng.uniform(0.6, 1.3) + rng.uniform(-30, 30)
    image *= rng.uniform(0.85, 1.15, 3)  # white balance
    image = np.clip(image, 0, 255).astype(np.uint8)
    blur = rng.random()
    if blur < 0.3:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.5, 2.0))
    elif blur < 0.4:
        length = int(rng.integers(3, 12))
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2] = 1 / length
        rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), rng.uniform(0, 180), 1)
        image = cv2.filter2D(image, -1, cv2.warpAffine(kernel, rot, (length, length)))
    noise = rng.normal(0, rng.uniform(0, 8), image.shape)
    return np.clip(image + noise, 0, 255).astype(np.uint8)


def _load_backgrounds(folder, size, limit=500):
    if not folder:
        return []
    images = []
    for path in sorted(Path(folder).glob("*"))[:limit]:
        image = cv2.imread(str(path))
        if image is not None:
            side = min(image.shape[:2])
            y, x = (image.shape[0] - side) // 2, (image.shape[1] - side) // 2
            images.append(cv2.resize(image[y:y + side, x:x + side], (size, size)))
    return images


# ---------------------------------------------------------------- primitif gambar


def _polar(c, angle_deg, radius):
    a = np.radians(angle_deg)
    return float(c + radius * np.sin(a)), float(c - radius * np.cos(a))


def _side(c, angle_deg, radius, offset):
    x, y = _polar(c, angle_deg, radius)
    a = np.radians(angle_deg)
    return x + offset * np.cos(a), y + offset * np.sin(a)


def _radial(image, c, angle, start, stop, width, color, offset=(0, 0)):
    ends = np.float32([_polar(c, angle, start), _polar(c, angle, stop)]) + offset
    p1, p2 = (tuple(int(v) for v in np.round(e * 2**SUBPIXEL_BITS)) for e in ends)
    cv2.line(image, p1, p2, color, max(1, int(round(width))), cv2.LINE_AA, SUBPIXEL_BITS)


def _disc(image, x, y, r, color):
    center = (int(round(x * 2**SUBPIXEL_BITS)), int(round(y * 2**SUBPIXEL_BITS)))
    cv2.circle(image, center, int(round(r * 2**SUBPIXEL_BITS)), color, -1, cv2.LINE_AA,
               SUBPIXEL_BITS)


def _centered_text(image, text, x, y, scale, color, font, thickness):
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(image, text, (int(x - w / 2), int(y + h / 2)), font, scale, color, thickness,
                cv2.LINE_AA)


def _circle(cx, cy, r, n):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.float32(np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)]))


def _jitter(rng, color, amount=15):
    return tuple(int(v) for v in np.clip(np.asarray(color) + rng.integers(-amount, amount + 1, 3),
                                         0, 255))


def _darker(color):
    return tuple(int(v * 0.6) for v in color)
