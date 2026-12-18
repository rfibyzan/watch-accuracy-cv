import shutil
import subprocess

import cv2
import numpy as np
import pytest

from beacon.image import decode_beacon
from capture.source import VideoError, VideoFileSource
from tools.synthetic_watch import WatchParams, watch_seconds

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg tidak ada")


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def test_watch_seconds_applies_rate():
    p = WatchParams(rate_s_per_day=86.4, offset_s=2, beats_per_s=0)
    t = p.start_unix + 100
    assert watch_seconds(t, p) - t == pytest.approx(2.1, abs=1e-5)


def test_hands_show_local_time():
    """Jam tangan disetel ke waktu lokal: jarumnya sama dengan jam UTC yang maju 7 jam."""
    from dataclasses import replace

    from tools.synthetic_watch import render_frame
    p = WatchParams()
    t = p.start_unix + 3
    local = render_frame(t, replace(p, utc_offset_s=7 * 3600))
    shifted = render_frame(t, replace(p, offset_s=7 * 3600))
    assert np.array_equal(local, shifted)
    assert not np.array_equal(local, render_frame(t, p))


def test_local_utc_offset_follows_laptop_time_zone():
    import time

    from tools.synthetic_watch import local_utc_offset
    t = WatchParams.start_unix
    assert local_utc_offset(t) == time.localtime(t).tm_gmtoff


def test_watch_seconds_steps_with_beat():
    p = WatchParams(beats_per_s=8)
    assert watch_seconds(p.start_unix + 0.12, p) == p.start_unix
    assert watch_seconds(p.start_unix + 0.13, p) == p.start_unix + 0.125


def test_reads_all_frames_twice(make_clip):
    path, _ = make_clip(duration_s=4)
    source = VideoFileSource(path)
    assert len(list(source)) == len(list(source)) == 60


def test_max_frames_strides(make_clip):
    path, _ = make_clip(duration_s=4)
    frames = list(VideoFileSource(path, max_frames=20))
    assert len(frames) <= 20
    assert frames[1].index == 3
    assert frames[1].media_time == pytest.approx(0.2, abs=1e-3)


def test_beacon_readable_after_encoding(make_clip):
    path, p = make_clip(duration_s=4, noise_sigma=6, blur_px=2, tilt_deg=8)
    errors = []
    for frame in VideoFileSource(path):
        reading = decode_beacon(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY))
        if reading:
            errors.append(reading.unix_ms / 1000 + 0.05 - (p.start_unix + frame.media_time))
    assert len(errors) >= 0.7 * 60
    assert np.abs(errors).max() < 0.07


@needs_ffmpeg
def test_variable_frame_rate_uses_timestamps(make_clip, tmp_path):
    path, _ = make_clip(duration_s=4)
    out = tmp_path / "vfr.mp4"
    ffmpeg("-i", path, "-vf", "setpts='if(lt(N,30),N/15,2+(N-30)*2/15)/TB'",
           "-fps_mode", "vfr", out)
    expected = [n / 15 if n < 30 else 2 + (n - 30) * 2 / 15 for n in range(60)]
    times = [f.media_time for f in VideoFileSource(out)]
    assert times == pytest.approx(expected, abs=0.02)


@needs_ffmpeg
def test_rotated_phone_video_is_upright(make_clip, tmp_path):
    path, _ = make_clip(duration_s=4)
    out = tmp_path / "rotated.mp4"
    ffmpeg("-display_rotation", "90", "-i", path, "-c", "copy", out)
    assert next(iter(VideoFileSource(out))).image.shape[:2] == (1280, 720)


@pytest.mark.parametrize("content", [b"", b"bukan video"])
def test_bad_file(tmp_path, content):
    path = tmp_path / "rusak.mp4"
    path.write_bytes(content)
    with pytest.raises(VideoError):
        VideoFileSource(path)


def test_missing_file(tmp_path):
    with pytest.raises(VideoError):
        VideoFileSource(tmp_path / "tidak_ada.mp4")
