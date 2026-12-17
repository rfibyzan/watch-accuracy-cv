import numpy as np
import pytest

from ai.convert import (
    convert, convert_pose_row, hands_from_boxes, parse_map, read_names, watches_from_boxes,
)


def box_of(p, q):
    return np.array([min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1])])


def test_hand_boxes_share_pivot():
    center = np.array([0.5, 0.5])
    tips = [np.array([0.7, 0.3]), np.array([0.2, 0.45]), np.array([0.55, 0.9])]
    pivot, found = hands_from_boxes([box_of(center, t) for t in tips])
    assert pivot == pytest.approx(center)
    for want, got in zip(tips, found):
        assert got == pytest.approx(want)


def test_point_classes_and_hand_boxes():
    names = ["watch", "pusat", "hour", "minute"]
    mapping = parse_map("watch=watch,pusat=center,hour=hour_box,minute=minute_box")
    rows = [(0, 0.5, 0.5, 0.8, 0.8), (1, 0.5, 0.5, 0.02, 0.02),
            (2, 0.6, 0.45, 0.2, 0.1), (3, 0.4, 0.65, 0.2, 0.3)]
    [watch] = watches_from_boxes(rows, names, mapping)
    assert watch.points["center"] == pytest.approx([0.5, 0.5])
    assert watch.points["hour"] == pytest.approx([0.7, 0.4])
    assert watch.points["minute"] == pytest.approx([0.3, 0.8])


def test_unmapped_class_is_an_error():
    with pytest.raises(KeyError):
        watches_from_boxes([(0, 0.5, 0.5, 0.1, 0.1)], ["aneh"], {})


def test_pose_rows_are_reordered():
    row = "3 0.5 0.5 0.4 0.4 0.1 0.2 2 0.3 0.4 1 0.5 0.6 0"
    out = convert_pose_row(row, parse_map("0=minute,1=center,2=ignore")).split()
    assert out[0] == "0"
    kpts = np.array(out[5:], float).reshape(5, 3)
    assert kpts[0] == pytest.approx([0.3, 0.4, 2])  # center
    assert kpts[3] == pytest.approx([0.1, 0.2, 2])  # minute
    assert kpts[1, 2] == 0 and kpts[4, 2] == 0


def test_convert_roboflow_folder(tmp_path):
    src = tmp_path / "rf"
    (src / "train" / "images").mkdir(parents=True)
    (src / "train" / "labels").mkdir(parents=True)
    (src / "data.yaml").write_text("nc: 2\nnames: ['hour', 'minute']\n")
    (src / "train" / "images" / "a.jpg").write_bytes(b"x")
    (src / "train" / "labels" / "a.txt").write_text("0 0.6 0.45 0.2 0.1\n1 0.4 0.65 0.2 0.3\n")
    (src / "train" / "images" / "b.jpg").write_bytes(b"x")  # tanpa label, dilewati
    assert read_names(src) == ["hour", "minute"]
    counts = convert("detect", src, tmp_path / "out", parse_map("hour=hour_box,minute=minute_box"))
    assert counts == {"images": 1, "watches": 1, "skipped": 1}
    line = (tmp_path / "out" / "labels" / "train" / "rf_a.txt").read_text().split()
    assert len(line) == 20
    assert np.array(line[5:7], float) == pytest.approx([0.5, 0.5])


def test_read_names_block_style(tmp_path):
    (tmp_path / "data.yaml").write_text("names:\n  0: hour\n  1: minute\n")
    assert read_names(tmp_path) == ["hour", "minute"]
