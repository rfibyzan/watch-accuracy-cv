import numpy as np
import pytest

from ai.synth import (
    CANVAS, KEYPOINTS, _draw_watch, _random_style, hand_angles, render_sample, write_dataset,
    yolo_pose_line,
)


def direction(points, i):
    dx, dy = points[i, :2] - points[0, :2]
    return np.degrees(np.arctan2(dx, -dy)) % 360


@pytest.mark.parametrize("seed", range(5))
def test_keypoints_follow_hand_angles(seed):
    rng = np.random.default_rng(seed)
    style = _random_style(rng)
    style["has_seconds"] = True
    time_s = 4 * 3600 + 17 * 60 + 42.5
    _, _, points = _draw_watch(rng, style, time_s)
    assert points[0, :2] == pytest.approx([CANVAS / 2, CANVAS / 2])
    assert direction(points, 1) == pytest.approx(0, abs=1e-3)
    for i, want in zip((2, 3, 4), hand_angles(time_s)):
        assert direction(points, i) == pytest.approx(want, abs=1e-3)


def test_sample_is_reproducible_and_labels_are_inside_image():
    a = render_sample(np.random.default_rng(3), 320)
    b = render_sample(np.random.default_rng(3), 320)
    assert np.array_equal(a.image, b.image)
    assert a.image.shape == (320, 320, 3)
    visible = a.keypoints[:, 2] > 0
    assert visible[0]
    assert np.all((a.keypoints[visible, :2] >= 0) & (a.keypoints[visible, :2] < 320))
    x0, y0, x1, y1 = a.box
    assert 0 <= x0 < x1 < 320 and 0 <= y0 < y1 < 320


def test_projected_center_matches_homography():
    s = render_sample(np.random.default_rng(7), 320)
    center = s.homography @ [CANVAS / 2, CANVAS / 2, 1]
    assert s.keypoints[0, :2] == pytest.approx(center[:2] / center[2], abs=1e-3)


def test_label_line_has_box_and_five_keypoints():
    s = render_sample(np.random.default_rng(1), 320)
    values = yolo_pose_line(s, 320).split()
    assert len(values) == 1 + 4 + 3 * len(KEYPOINTS)
    assert values[0] == "0"
    numbers = np.array(values[1:], float)
    assert np.all((numbers >= 0) & (numbers <= 2))


def test_write_dataset_layout(tmp_path):
    yaml = write_dataset(tmp_path, 10, seed=1, size=160, val_fraction=0.2)
    assert "kpt_shape: [5, 3]" in yaml.read_text()
    assert len(list((tmp_path / "images" / "val").glob("*.jpg"))) == 2
    assert len(list((tmp_path / "labels" / "train").glob("*.txt"))) == 8
    assert len((tmp_path / "time.csv").read_text().splitlines()) == 11
