from dataclasses import dataclass, replace
from math import atan2, degrees, hypot

import cv2
import numpy as np

WORK_SIZE = 640  # sisi panjang citra untuk deteksi
N_ANGLES = 720
MIN_TWELVE_STRENGTH = 0.08
MAX_TWELVE_SNAP_DEG = 8.0
INDEX_WINDOW_DEG = 4.0
MIN_INDICES = 8
MIN_TWELVE_SIGMA_DEG = 0.1
UNKNOWN_TWELVE_SIGMA_DEG = 1.5  # arah 12 tidak terbaca dari indeks jam


@dataclass(frozen=True)
class Dial:
    cx: float
    cy: float
    r: float
    theta12_deg: float = 0.0
    theta12_sigma_deg: float = MIN_TWELVE_SIGMA_DEG


def detect_dial(images, exclude=None) -> Dial | None:
    grays = [_gray(image) for image in images]
    scale = WORK_SIZE / max(grays[0].shape)
    if exclude is not None:
        polygon = np.round(np.asarray(exclude)).astype(np.int32)
        for i, gray in enumerate(grays):
            grays[i] = cv2.fillConvexPoly(gray.copy(), polygon, int(np.median(gray)))

    circles = [c for c in (_find_circle(gray, scale) for gray in grays) if c is not None]
    if 2 * len(circles) <= len(grays):
        return None
    cx, cy, r = np.median(circles, axis=0)

    still = np.median(np.stack(grays), axis=0).astype(np.uint8)
    cx, cy, r = _refine(still, cx, cy, r)
    found = estimate_twelve(still, cx, cy, r)
    return Dial(cx, cy, r, *(found or (0.0, UNKNOWN_TWELVE_SIGMA_DEG)))


def dial_from_clicks(center, edge, twelve) -> Dial:
    (cx, cy), (ex, ey), (tx, ty) = center, edge, twelve
    angle = degrees(atan2(tx - cx, cy - ty))
    return Dial(cx, cy, hypot(ex - cx, ey - cy), angle, UNKNOWN_TWELVE_SIGMA_DEG)


def snap_twelve(image, dial: Dial) -> Dial:
    """Rapatkan arah 12 yang kira-kira ke indeks jam terdekat."""
    found = estimate_twelve(_gray(image), dial.cx, dial.cy, dial.r)
    if found:
        shift = (found[0] - dial.theta12_deg + 15) % 30 - 15
        if abs(shift) <= MAX_TWELVE_SNAP_DEG:
            return replace(dial, theta12_deg=dial.theta12_deg + shift, theta12_sigma_deg=found[1])
    return replace(dial, theta12_sigma_deg=UNKNOWN_TWELVE_SIGMA_DEG)


def estimate_twelve(gray, cx, cy, r) -> tuple[float, float] | None:
    """Arah 12 dan sigmanya (derajat), dengan anggapan 12 kira-kira di atas (+-15 derajat)."""
    polar = polar_unwrap(gray, cx, cy, r, 0.75, 0.98, N_ANGLES, 40).astype(float)
    profile = np.abs(polar - np.median(polar, axis=0)).mean(axis=1)
    if profile.sum() < N_ANGLES:  # praktis polos
        return None
    theta = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
    harmonic = np.sum(profile * np.exp(-12j * theta))
    if abs(harmonic) < MIN_TWELVE_STRENGTH * profile.sum():
        return None
    return _fit_indices(profile, float(np.degrees(-np.angle(harmonic) / 12)))


def _fit_indices(profile, rough):
    """Ukur tiap indeks sendiri-sendiri, supaya jarum menit hanya merusak satu dari dua belas."""
    angles = rough + 30.0 * np.arange(12)
    for _ in range(2):
        offsets = np.array([_peak_offset(profile, angle) for angle in angles])
        angles = angles + np.nan_to_num(offsets)
    deviation = angles - rough - 30.0 * np.arange(12)
    keep = np.isfinite(offsets)
    # Pusat dial yang meleset menggeser indeks mengikuti sinus; rata-ratanya tetap nol.
    phase = np.radians(30.0 * np.arange(12))
    design = np.column_stack([np.ones(12), np.sin(phase), np.cos(phase)])
    while keep.sum() >= MIN_INDICES:
        fit = np.linalg.lstsq(design[keep], deviation[keep], rcond=None)[0]
        residuals = np.abs(deviation - design @ fit)
        sigma = np.sqrt(np.sum(residuals[keep] ** 2) / (keep.sum() - 3))
        worst = int(np.argmax(np.where(keep, residuals, -1)))
        others = keep.copy()
        others[worst] = False
        if residuals[worst] < max(0.3, 2.5 * np.median(residuals[others])):
            error = max(sigma / np.sqrt(keep.sum()), MIN_TWELVE_SIGMA_DEG)
            return float(rough + fit[0]), float(error)
        keep = others
    return None


def _peak_offset(profile, angle):
    """Jarak titik berat puncak dari sudut dugaan, atau NaN jika tidak ada puncak."""
    offsets = np.arange(-INDEX_WINDOW_DEG, INDEX_WINDOW_DEG + 0.01, 0.1)
    bins = (angle + offsets) * N_ANGLES / 360
    values = np.interp(bins, np.arange(N_ANGLES), profile, period=N_ANGLES)
    if np.ptp(values) < 0.25 * np.ptp(profile):
        return np.nan
    weight = np.clip(values - (values.max() + values.min()) / 2, 0, None)
    return np.sum(weight * offsets) / weight.sum()


def polar_unwrap(gray, cx, cy, r, start, stop, n_angles, n_radii) -> np.ndarray:
    """Citra (sudut, radius) pada pita start*r sampai stop*r; sudut 0 = atas, searah jarum jam."""
    theta = 2 * np.pi * np.arange(n_angles) / n_angles
    radii = r * np.linspace(start, stop, n_radii)
    x = cx + np.outer(np.sin(theta), radii)
    y = cy - np.outer(np.cos(theta), radii)
    return cv2.remap(gray, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _find_circle(gray, scale):
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small, 5)
    side = min(small.shape)
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=side / 4,
                               param1=120, param2=60,
                               minRadius=int(side * 0.12), maxRadius=int(side * 0.5))
    if circles is None:
        return None
    return np.ravel(circles[0])[:3] / scale


def _edge_strength(gray, cx, cy, r):
    """Kuat tepi rata-rata tepat di lingkaran. Lingkaran yang mencampur dua tepi melewati
    celah di antara keduanya pada sebagian sudut, sehingga nilainya lebih rendah."""
    polar = polar_unwrap(gray, cx, cy, r, 0.985, 1.015, N_ANGLES, 7).astype(float)
    return float(np.abs(np.gradient(polar, axis=1)).max(axis=1).mean())


def _refine(gray, cx, cy, r):
    """Cocokkan lingkaran ke tepi dial yang paling tegas di sekitar tebakan awal."""
    start, stop, n_radii = 0.75, 1.25, 200
    radii = np.linspace(start, stop, n_radii)
    theta = 2 * np.pi * np.arange(N_ANGLES) / N_ANGLES
    for window in (0.06, 0.03):
        polar = polar_unwrap(gray, cx, cy, r, start, stop, N_ANGLES, n_radii).astype(float)
        slope = cv2.GaussianBlur(np.gradient(polar, axis=1), (9, 1), 0)
        edge = np.argmax(np.abs(slope.mean(axis=0)))
        near = np.abs(radii - radii[edge]) <= window
        found = r * radii[near][np.argmax(np.abs(slope[:, near]), axis=1)]
        # jarak tepi per sudut = r + dx sin - dy cos
        design = np.column_stack([np.ones(N_ANGLES), np.sin(theta), -np.cos(theta)])
        keep = np.abs(found - np.median(found)) <= 0.04 * r
        shift = np.linalg.lstsq(design[keep], found[keep], rcond=None)[0]
        r, cx, cy = float(shift[0]), float(cx + shift[1]), float(cy + shift[2])
    return cx, cy, r
