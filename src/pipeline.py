"""Alur pengukuran satu video: waktu acuan -> jarum detik -> selisih dan laju."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from analysis.regression import (
    MIN_HARMONIC_DURATION_S, MIN_POINTS, RateFit, fit_rate, ticks_once_per_second,
)
from beacon.image import decode_beacon
from reference.base import FrameTimes, TimeReference
from reference.beacon import BeaconNotFound, BeaconReference
from reference.file_clock import FileClockReference
from vision.angle import angle_to_seconds, unwrap_seconds, wrap30
from vision.dial import UNKNOWN_TWELVE_SIGMA_DEG, Dial, detect_dial
from vision.hands import HandTrack, track_second_hand
from vision.keypoints import (
    coarse_offset, dial_from_keypoints, full_offset, hand_angle, load_model, refine_hand,
    time_from_angles, utc_offset,
)
from vision.motion import moved_during_recording

MIN_READ_FRACTION = 0.5
MAX_PLAUSIBLE_RATE = 300.0
COARSE_SAMPLES = 9  # frame yang dibaca model untuk jarum jam dan menit
QUARTZ_LAG_S = 0.5  # jarum yang diam satu detik rata-rata tertinggal setengah detik


class MeasurementRejected(Exception):
    pass


@dataclass(frozen=True)
class Measurement:
    fit: RateFit
    times: FrameTimes
    track: HandTrack
    errors: np.ndarray  # bacaan mentah per frame terhadap acuan, detik
    offset_s: float | None  # None jika acuannya tidak absolut
    sigma_offset: float
    warnings: list[str]
    notes: list[str] = field(default_factory=list)
    # Selisih penuh (lebih dari +-30 detik) dari jarum jam dan menit; None tanpa model AI.
    full_offset_s: float | None = None


def propose_dial(source, samples=9, model=None) -> Dial | None:
    """Model keypoint lebih dulu jika tersedia, lalu deteksi lingkaran klasik."""
    positions = np.linspace(0, source.frame_count - 1, samples).astype(int)
    images = list(_pick(source, positions).values())
    return _dial_by_model(images, model or load_model()) or _dial_in(images)


def measure_with_fallback(source, dial: Dial) -> Measurement:
    """Pakai kode waktu; jika tidak ada, hanya laju dari clock kamera."""
    try:
        return measure(source, BeaconReference(), dial)
    except BeaconNotFound:
        warning = ("Kode waktu NTP tidak terbaca. Hasil memakai clock kamera, "
                   "sehingga selisih terhadap NTP tidak diketahui.")
        return measure(source, FileClockReference(), dial, [warning])


def measure(source, reference: TimeReference, dial: Dial, warnings=(), model=None) -> Measurement:
    times = reference.resolve(source)
    warnings = [*warnings, *times.warnings]
    track = track_second_hand(source, times.t_ref, dial)
    if track.read_fraction < MIN_READ_FRACTION or len(track.t_ref) < MIN_POINTS:
        raise MeasurementRejected(
            f"Jarum detik hanya terbaca di {track.read_fraction:.0%} frame. Pastikan lingkaran "
            "dial tepat, jam terlihat tajam tanpa pantulan, dan rekaman cukup panjang."
        )

    seconds = angle_to_seconds(track.angle_deg, dial.theta12_deg)
    watch = unwrap_seconds(seconds, track.t_ref)
    fit = fit_rate(track.t_ref, watch)

    if np.ptp(track.t_ref) < MIN_HARMONIC_DURATION_S:
        warnings.append("Rekaman kurang dari 55 detik, sehingga efek kamera miring tidak "
                        "bisa dikoreksi. Rekam 1 menit penuh untuk hasil yang lebih baik.")
    if abs(fit.rate_s_per_day) > MAX_PLAUSIBLE_RATE:
        warnings.append("Laju di luar ±300 s/d, kemungkinan salah deteksi.")
    if moved_during_recording(source, dial):
        warnings.append("Posisi jam di video bergeser atau berputar selama rekaman, sehingga "
                        "hasilnya bisa salah. Pakai penyangga HP lalu rekam ulang.")
    if dial.theta12_sigma_deg >= UNKNOWN_TWELVE_SIGMA_DEG:
        warnings.append("Arah angka 12 tidak bisa dipastikan dari indeks jam, sehingga "
                        "ketidakpastian selisih diperbesar.")

    offset, notes = fit.offset_s, []
    if ticks_once_per_second(track.t_ref, fit.residuals):
        offset = wrap30(offset + QUARTZ_LAG_S)
        notes.append("Jarum bergerak sekali per detik (jam quartz). Selisih sudah dikoreksi "
                     "0,5 detik karena jarum diam di antara dua detak.")

    full = None
    if times.absolute:
        full = _full_offset(source, times.t_ref, dial, offset, model or load_model())
        if full is not None and abs(full) >= 30:
            notes.append("Jarum jam dan menit dibaca oleh model AI, sehingga selisih di atas "
                         "30 detik juga terukur.")

    center = fit.offset_s
    raw = seconds - track.t_ref % 60
    return Measurement(
        fit=fit,
        times=times,
        track=track,
        errors=center + wrap30(raw - center),
        offset_s=offset if times.absolute else None,
        sigma_offset=float(np.sqrt(fit.sigma_offset**2 + times.sigma_s**2
                                   + (dial.theta12_sigma_deg / 6) ** 2)),
        warnings=warnings,
        notes=notes if times.absolute else [],
        full_offset_s=full,
    )


def _dial_by_model(images, model) -> Dial | None:
    if model is None or not images:
        return None
    middle = images[len(images) // 2]
    found = model.predict(middle)
    if not found:
        return None
    still = np.median(np.stack([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in images]), axis=0)
    return dial_from_keypoints(found[0], still.astype(np.uint8))


def _full_offset(source, t_ref, dial, fine_offset, model) -> float | None:
    """Model membaca jarum jam dan menit secara kasar, lalu jarum menit dirapatkan secara klasik
    pada median frame (jarum detik hilang di median). Selisih halus memilih kelipatan menitnya."""
    if model is None:
        return None
    positions = np.linspace(0, source.frame_count - 1, COARSE_SAMPLES).astype(int)
    picked = _pick(source, positions)
    hours, minutes = [], []
    for image in picked.values():
        found = [k for k in model.predict(image)
                 if np.hypot(*(k.points[0] - (dial.cx, dial.cy))) < 0.3 * dial.r]
        if found:
            hour, minute = (hand_angle(found[0], n, dial.theta12_deg) for n in ("hour", "minute"))
            if hour is not None and minute is not None:
                hours.append(hour)
                minutes.append(minute)
    if len(minutes) < len(picked) / 2:
        return None
    still = np.median([cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in picked.values()], axis=0)
    minute = refine_hand(still.astype(np.uint8), dial, _circular_median(minutes))
    if minute is None:
        return None
    t_mid = float(np.mean([t_ref[i] for i in picked]))
    time12 = time_from_angles(_circular_median(hours), minute)
    return full_offset(fine_offset, coarse_offset(time12, t_mid, utc_offset(t_mid)))


def _circular_median(angles_deg):
    angles = np.asarray(angles_deg)
    mean = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(angles)))))
    return float((mean + np.median((angles - mean + 180) % 360 - 180)) % 360)


def _pick(source, positions) -> dict[int, np.ndarray]:
    wanted = {int(p) for p in positions}
    return {i: frame.image for i, frame in enumerate(source) if i in wanted}


def _dial_in(images) -> Dial | None:
    if not images:
        return None
    readings = (decode_beacon(cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)) for i in images)
    beacon = next((r.corners for r in readings if r), None)
    return detect_dial(images, exclude=beacon)
