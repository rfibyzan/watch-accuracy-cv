import numpy as np
import pytest

import pipeline
from analysis.metrics import pair_rate
from capture.source import VideoFileSource
from tools.synthetic_watch import WatchParams, render_frame, true_dial
from vision.keypoints import (
    DEFAULT_PATH, TWELVE_RADIUS, WatchKeypoints, coarse_offset, decode, dial_from_keypoints, full_offset,
    letterbox, load_model, read_time12, refine_hand,
)
from vision.dial import Dial


def watch_keypoints(cx, cy, r, time_s, theta12=0.0, score=0.9):
    """Keypoint sempurna untuk jam yang menunjukkan time_s (detik sejak 12.00)."""
    def at(angle, k):
        a = np.radians(angle + theta12)
        return [cx + k * r * np.sin(a), cy - k * r * np.cos(a)]
    points = np.array([[cx, cy], at(0, TWELVE_RADIUS), at(time_s / 120, 0.5),
                       at(time_s / 10, 0.8), at(time_s * 6, 0.9)])
    box = np.array([cx - 1.1 * r, cy - 1.1 * r, cx + 1.1 * r, cy + 1.1 * r])
    return WatchKeypoints(box, score, points, np.ones(5))


def test_letterbox_and_decode_return_original_pixels():
    image = np.zeros((360, 640, 3), np.uint8)
    blob, scale, pad = letterbox(image, 320)
    assert blob.shape == (1, 3, 320, 320)
    assert scale == pytest.approx(0.5) and pad == (0, 70)
    # Dua kandidat bertumpuk untuk jam yang sama dan satu kandidat lemah.
    rows = []
    for score, shift in ((0.9, 0), (0.8, 2), (0.1, 50)):
        cx, cy = 160 + shift, 160
        kpts = [cx, cy, 0.95, cx, cy - 40, 0.9, cx + 20, cy, 0.9, cx, cy + 50, 0.9, 0, 0, 0.1]
        rows.append([cx, cy, 120, 120, score, *kpts])
    found = decode(np.array(rows, np.float32).T[None], scale, pad)
    assert len(found) == 1
    kp = found[0]
    assert kp.score == pytest.approx(0.9)
    assert kp.points[0] == pytest.approx([320, 180])
    assert kp.box == pytest.approx([200, 60, 440, 300])
    assert kp.point("second") is None


@pytest.mark.parametrize("time_s", [0, 3 * 3600 + 59 * 60 + 50, 11 * 3600 + 30 * 60 + 5])
@pytest.mark.parametrize("theta12", [0, 37])
def test_read_time12(time_s, theta12):
    kp = watch_keypoints(300, 200, 100, time_s, theta12)
    got = read_time12(kp, theta12)
    assert (got - time_s + 21600) % 43200 - 21600 == pytest.approx(0, abs=1e-6)


def test_coarse_offset_wraps_around_twelve():
    t = 43200 * 5 + 43190.0  # 10 detik sebelum pergantian 12 jam
    shown = (t + 25200 - 75) % 43200  # zona +7 jam, jam lambat 75 detik
    assert coarse_offset(shown, t, 25200) == pytest.approx(-75)


@pytest.mark.parametrize("rough_error", [-9, 0, 11])
def test_refine_minute_hand_on_still_image(rough_error):
    import cv2
    p = WatchParams(noise_sigma=4, blur_px=1, tilt_deg=0)
    frames = [cv2.cvtColor(render_frame(p.start_unix + t, p), cv2.COLOR_BGR2GRAY)
              for t in np.linspace(0, 59, 9)]
    still = np.median(frames, axis=0).astype(np.uint8)
    true_minute = (p.start_unix + 29.5) / 10 % 360
    dial = Dial(*true_dial(p))
    got = refine_hand(still, dial, true_minute + rough_error)
    assert (got - true_minute + 180) % 360 - 180 == pytest.approx(0, abs=1.0)  # 10 detik


def test_full_offset_combines_minute_and_second_hand():
    assert full_offset(12.4, 135.0) == pytest.approx(132.4)
    assert full_offset(-29.0, -88.0) == pytest.approx(-89.0)
    assert full_offset(0.0, 31.0) is None  # bacaan menit tidak cocok dengan kelipatan menit
    assert full_offset(5.0, None) is None


def test_pair_rate_with_full_offsets_has_no_twelve_hour_limit():
    day = 86400
    result = pair_rate(0, 10.0, 0.05, day, 20.0, 0.05, full1=70.0, full2=140.0)
    assert result.rate_s_per_day == pytest.approx(70)
    assert "model AI" in result.warnings[0]
    plain = pair_rate(0, 10.0, 0.05, day, 20.0, 0.05)
    assert plain.rate_s_per_day == pytest.approx(10)
    assert "12 jam" in plain.warnings[0]
    # Dalam 12 jam, jarum detik saja yang dipakai walau bacaan AI ada.
    short = pair_rate(0, 10.0, 0.05, day / 4, 12.0, 0.05, full1=70.0, full2=200.0)
    assert short.rate_s_per_day == pytest.approx(8)


@pytest.mark.parametrize("rotation", [0, 70])
def test_dial_from_rough_keypoints_is_refined(rotation):
    import cv2
    p = WatchParams(noise_sigma=4, blur_px=1)
    image = render_frame(p.start_unix + 7, p)
    cx, cy, r = true_dial(p)
    turn = cv2.getRotationMatrix2D((cx, cy), -rotation, 1)
    gray = cv2.warpAffine(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), turn, image.shape[1::-1],
                          borderMode=cv2.BORDER_REPLICATE)
    rough = watch_keypoints(cx + 6, cy - 5, r * 1.08, 0, theta12=rotation + 4)
    dial = dial_from_keypoints(rough, gray)
    assert np.hypot(dial.cx - cx, dial.cy - cy) < 0.02 * r
    assert dial.r == pytest.approx(r, rel=0.03)
    assert (dial.theta12_deg - rotation + 180) % 360 - 180 == pytest.approx(0, abs=0.5)


def test_twelve_keypoint_near_hub_is_ignored():
    """Dial tanpa tanda 12 khusus: model menaruh titik 12 dekat poros. Radius dan arah 12
    harus tetap benar, dari kotak casing dan indeks jam."""
    import cv2
    p = WatchParams(noise_sigma=4, blur_px=1)
    gray = cv2.cvtColor(render_frame(p.start_unix + 7, p), cv2.COLOR_BGR2GRAY)
    cx, cy, r = true_dial(p)
    kp = watch_keypoints(cx, cy, r, 0)
    kp.points[1] = [cx + 0.11 * r, cy - 0.11 * r]  # 46 derajat, 0,15 radius
    dial = dial_from_keypoints(kp, gray)
    assert dial.r == pytest.approx(r, rel=0.03)
    assert (dial.theta12_deg + 180) % 360 - 180 == pytest.approx(0, abs=0.5)


def test_model_center_error_does_not_trap_edge_fit():
    """Galat pusat model sebesar biasanya (0,04 r) tidak boleh membuat tepi dial
    tercampur dengan tepi casing."""
    import cv2
    cv2.setRNGSeed(0)  # noise render_frame memakai RNG global OpenCV
    p = WatchParams(tilt_deg=8, noise_sigma=6, blur_px=2)
    gray = cv2.cvtColor(render_frame(p.start_unix + 7, p), cv2.COLOR_BGR2GRAY)
    cx, cy, r = true_dial(p)
    expected = dial_from_keypoints(watch_keypoints(cx, cy, r, 0), gray)
    dial = dial_from_keypoints(watch_keypoints(cx, cy - 0.04 * r, r, 0), gray)
    assert np.hypot(dial.cx - expected.cx, dial.cy - expected.cy) < 0.01 * r
    assert dial.r == pytest.approx(expected.r, rel=0.01)


def test_missing_model_file_means_classical_only(tmp_path):
    assert load_model(tmp_path / "tidak-ada.onnx") is None


class FakeModel:
    """Model palsu yang melihat jam di posisi sebenarnya, dengan jarum menit meleset."""

    def __init__(self, p: WatchParams, shown_s, minute_error_deg=0.0):
        self.dial = true_dial(p)
        self.shown_s = shown_s + minute_error_deg * 10  # 1 derajat jarum menit = 10 detik

    def predict(self, image):
        return [watch_keypoints(*self.dial, self.shown_s)]


def test_pipeline_reads_offset_beyond_thirty_seconds(make_clip, monkeypatch):
    path, p = make_clip(offset_s=95.0, duration_s=30, tilt_deg=4, noise_sigma=4, blur_px=1)
    monkeypatch.setattr(pipeline, "utc_offset", lambda _: 0.0)
    # Jarum menit dari model meleset 6 derajat (1 menit); perapatan klasik harus membetulkannya.
    model = FakeModel(p, (p.start_unix + 15 + 95.0) % 43200, minute_error_deg=6)
    source = VideoFileSource(path)
    dial = pipeline.propose_dial(source, model=model)
    cx, cy, r = true_dial(p)
    assert np.hypot(dial.cx - cx, dial.cy - cy) < 0.02 * r
    m = pipeline.measure(source, pipeline.BeaconReference(), dial, model=model)
    assert m.offset_s == pytest.approx(-25.0, abs=0.15)  # jarum detik saja: 95 - 120
    assert m.full_offset_s == pytest.approx(95.0, abs=0.15)
    assert any("AI" in note for note in m.notes)


@pytest.mark.skipif(not DEFAULT_PATH.is_file(), reason="file model tidak ada di models/")
def test_real_model_two_sessions_error_below_one_second_per_day(make_clip):
    """Kriteria yang sama dengan jalur klasik, dengan dial dari model hasil training."""
    model = load_model(DEFAULT_PATH)
    real = dict(tilt_deg=8, noise_sigma=6, blur_px=2, rate_s_per_day=5)
    sessions = []
    for extra in (dict(offset_s=10), dict(offset_s=11.25, start_unix=WatchParams.start_unix + 21600)):
        path, _ = make_clip(**real, **extra)
        source = VideoFileSource(path)
        dial = pipeline.propose_dial(source, model=model)
        sessions.append(pipeline.measure(source, pipeline.BeaconReference(), dial, model=model))
    a, b = sessions
    result = pair_rate(a.fit.t_mid, a.offset_s, a.sigma_offset, b.fit.t_mid, b.offset_s, b.sigma_offset)
    assert abs(result.rate_s_per_day - 5) < 1
