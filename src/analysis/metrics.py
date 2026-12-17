from dataclasses import dataclass, field

import numpy as np

from vision.angle import wrap30

COSC_MIN, COSC_MAX = -4.0, 6.0
MAX_UNAMBIGUOUS_GAP_S = 12 * 3600


@dataclass(frozen=True)
class PairResult:
    rate_s_per_day: float
    u95: float
    gap_days: float
    warnings: list[str] = field(default_factory=list)


def pair_rate(t1, offset1, sigma1, t2, offset2, sigma2, full1=None, full2=None) -> PairResult:
    """full1/full2: selisih lengkap dari jarum jam dan menit (model AI). Hanya dipakai jika
    jarak sesi lebih dari 12 jam; di bawah itu jarum detik saja sudah tidak ambigu."""
    if t1 == t2:
        raise ValueError("Kedua sesi direkam pada waktu yang sama")
    if t2 < t1:
        t1, offset1, t2, offset2, full1, full2 = t2, offset2, t1, offset1, full2, full1

    gap_days = (t2 - t1) / 86400
    warnings = []
    if full1 is not None and full2 is not None and t2 - t1 > MAX_UNAMBIGUOUS_GAP_S:
        return PairResult(
            rate_s_per_day=float((full2 - full1) / gap_days),
            u95=float(2 * np.hypot(sigma1, sigma2) / gap_days),
            gap_days=gap_days,
            warnings=["Jarak sesi lebih dari 12 jam, jadi laju memakai bacaan jarum menit oleh "
                      "model AI. Pastikan selisih tiap sesi masuk akal."],
        )
    if t2 - t1 > MAX_UNAMBIGUOUS_GAP_S:
        warnings.append(
            "Jarak sesi lebih dari 12 jam. Jika jam bergeser lebih dari 30 detik, "
            "laju yang tampil bisa salah karena hanya jarum detik yang dibaca."
        )
    return PairResult(
        rate_s_per_day=float(wrap30(offset2 - offset1) / gap_days),
        u95=float(2 * np.hypot(sigma1, sigma2) / gap_days),
        gap_days=gap_days,
        warnings=warnings,
    )


def cosc_status(rate, u95) -> str:
    low, high = rate - u95, rate + u95
    if COSC_MIN <= low and high <= COSC_MAX:
        return "di dalam rentang"
    if high < COSC_MIN or low > COSC_MAX:
        return "di luar rentang"
    return "belum dapat dipastikan"


def error_amplitude(errors) -> float:
    return float(np.ptp(errors) / 2)
