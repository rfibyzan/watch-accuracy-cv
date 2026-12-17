"""Ubah dataset jam publik (ekspor Roboflow format YOLO) ke format keypoint proyek ini.

Dua jenis masukan:
- detect: label kotak "kelas cx cy w h". Tiap kelas dipetakan lewat --map ke salah satu peran:
    watch          kotak jam
    center, twelve, hour, minute, second
                   kotak kecil di sekitar titik; keypoint = pusat kotak
    hour_box, minute_box, second_box
                   kotak yang membungkus seluruh jarum; poros di satu sudut kotak, ujung jarum
                   di sudut seberangnya
    ignore         dibuang
- pose: label YOLO-pose dengan urutan keypoint sendiri. --map memetakan indeks keypoint
  sumber ke nama keypoint kita, misalnya "0=center,1=hour,2=minute".

Contoh:
    python -m ai.convert detect data/raw/watchhands data/public/watchhands \
        --map hour=hour_box,minute=minute_box,second=second_box
"""
import argparse
import itertools
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai.synth import KEYPOINTS, TWELVE_RADIUS, write_yaml

POINT_ROLES = set(KEYPOINTS)
HAND_BOX_ROLES = {"hour_box": "hour", "minute_box": "minute", "second_box": "second"}
ROLES = POINT_ROLES | set(HAND_BOX_ROLES) | {"watch", "ignore"}
SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CASE_MARGIN = 1.15  # kotak jam perkiraan, pecahan jarak pusat ke ujung jarum terpanjang

# Pemetaan awal untuk dataset Roboflow Universe yang ditemukan. Periksa dulu nama kelasnya di
# data.yaml hasil ekspor, karena pemilik dataset bisa mengubahnya.
PRESETS = {
    "watchhands": "hour=hour_box,minute=minute_box,second=second_box",
    "analog-clock-reader": ("Center0=center,12=twelve,H-Tip=hour,M_Tip=minute,"
                            "Center-H_Tip-M_Tip=ignore,0=ignore,1=ignore,2=ignore"),
}


@dataclass
class Watch:
    box: np.ndarray | None  # x0, y0, x1, y1 dalam piksel ternormalisasi (0..1)
    points: dict  # nama keypoint -> (x, y)


def parse_map(text) -> dict[str, str]:
    mapping = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        source, _, role = item.partition("=")
        if not role:
            raise ValueError(f"Format pemetaan salah: {item!r}, harus sumber=peran")
        mapping[source.strip()] = role.strip()
    return mapping


def read_names(root) -> list[str]:
    """Nama kelas dari data.yaml ekspor Roboflow (format names: [..] atau daftar baris)."""
    text = (Path(root) / "data.yaml").read_text(encoding="utf8")
    inline = re.search(r"^names:\s*\[(.*)\]", text, re.M)
    if inline:
        return [n.strip().strip("'\"") for n in inline.group(1).split(",")]
    block = re.search(r"^names:\s*\n((?:\s+.*\n?)+)", text, re.M)
    if not block:
        raise ValueError("data.yaml tidak berisi names")
    names = []
    for line in block.group(1).splitlines():
        line = line.strip()
        if line.startswith("-"):
            names.append(line[1:].strip().strip("'\""))
        elif ":" in line:
            names.append(line.split(":", 1)[1].strip().strip("'\""))
    return names


def watches_from_boxes(rows, names, mapping) -> list[Watch]:
    """rows: (kelas, cx, cy, w, h) ternormalisasi. Kelas yang tidak dipetakan dianggap salah."""
    boxes, points, hands = [], [], []
    for cls, cx, cy, w, h in rows:
        name = names[int(cls)]
        if name not in mapping:
            raise KeyError(f"Kelas {name!r} belum dipetakan. Tambahkan ke --map.")
        role = mapping[name]
        if role not in ROLES:
            raise ValueError(f"Peran tidak dikenal: {role!r}")
        box = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        if role == "watch":
            boxes.append(box)
        elif role in POINT_ROLES:
            points.append((role, np.array([cx, cy])))
        elif role in HAND_BOX_ROLES:
            hands.append((HAND_BOX_ROLES[role], box))

    groups = [Watch(b, {}) for b in boxes] or [Watch(None, {})]
    members = [([], []) for _ in groups]
    for role, xy in points:
        members[_owner(groups, xy)][0].append((role, xy))
    for role, box in hands:
        members[_owner(groups, (box[:2] + box[2:]) / 2)][1].append((role, box))
    watches = []
    for watch, (own_points, own_hands) in zip(groups, members):
        watch.points = dict(own_points)
        if own_hands:
            center = watch.points.get("center")
            pivot, tips = hands_from_boxes([b for _, b in own_hands], center)
            watch.points.setdefault("center", pivot)
            for (role, _), tip in zip(own_hands, tips):
                watch.points.setdefault(role, tip)
        if watch.points or watch.box is not None:
            watches.append(watch)
    return watches


def hands_from_boxes(boxes, center=None):
    """Poros = sudut kotak yang sama untuk semua jarum; ujung = sudut di seberangnya."""
    corners = [np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]) for b in boxes]
    if center is not None:
        picks = [int(np.argmin(np.linalg.norm(c - center, axis=1))) for c in corners]
    else:
        best = None
        for combo in itertools.product(range(4), repeat=len(corners)):
            chosen = np.array([c[k] for c, k in zip(corners, combo)])
            spread = np.sum((chosen - chosen.mean(axis=0)) ** 2)
            if best is None or spread < best[0]:
                best = spread, combo
        picks = list(best[1])
        center = np.mean([c[k] for c, k in zip(corners, picks)], axis=0)
    tips = [c[(k + 2) % 4] for c, k in zip(corners, picks)]
    return np.asarray(center), tips


def watch_label(watch: Watch) -> str | None:
    """Baris label YOLO-pose; None jika tidak ada pusat jam."""
    center = watch.points.get("center")
    if center is None:
        return None
    box = watch.box
    if box is None:
        reach = max([np.linalg.norm(np.subtract(p, center)) for n, p in watch.points.items()
                     if n != "center"] or [0.0])
        if reach == 0:
            return None
        r = reach * CASE_MARGIN / (TWELVE_RADIUS if "twelve" in watch.points else 0.9)
        box = np.array([center[0] - r, center[1] - r, center[0] + r, center[1] + r])
    box = np.clip(box, 0, 1)
    parts = [f"{float(v):.6f}" for v in
             ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2, box[2] - box[0], box[3] - box[1])]
    for name in KEYPOINTS:
        if name in watch.points:
            x, y = np.clip(watch.points[name], 0, 1)
            parts += [f"{float(x):.6f}", f"{float(y):.6f}", "2"]
        else:
            parts += ["0.000000", "0.000000", "0"]
    return "0 " + " ".join(parts)


def convert_pose_row(row, mapping) -> str:
    """Baris YOLO-pose sumber -> baris dengan urutan keypoint kita."""
    values = [float(v) for v in row.split()]
    box, kpts = values[1:5], np.array(values[5:]).reshape(-1, 3)
    out = np.zeros((len(KEYPOINTS), 3))
    for source, name in mapping.items():
        if name == "ignore":
            continue
        index = KEYPOINTS.index(name)
        out[index] = kpts[int(source)]
        if out[index, 2] > 0:
            out[index, 2] = 2
    parts = ["0", *(f"{v:.6f}" for v in box)]
    for x, y, v in out:
        parts += [f"{x:.6f}", f"{y:.6f}", str(int(v))]
    return " ".join(parts)


def convert(kind, source, out, mapping, prefix=None) -> dict[str, int]:
    source, out = Path(source), Path(out)
    prefix = prefix or source.name
    names = read_names(source) if kind == "detect" else None
    counts = {"images": 0, "watches": 0, "skipped": 0}
    for folder, split in SPLITS.items():
        images = source / folder / "images"
        if not images.is_dir():
            continue
        for image in sorted(p for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
            label = source / folder / "labels" / f"{image.stem}.txt"
            rows = label.read_text().split("\n") if label.exists() else []
            rows = [r for r in rows if r.strip()]
            if kind == "detect":
                parsed = [tuple(float(v) for v in r.split()[:5]) for r in rows]
                lines = [watch_label(w) for w in watches_from_boxes(parsed, names, mapping)]
            else:
                lines = [convert_pose_row(r, mapping) for r in rows]
            lines = [line for line in lines if line]
            if not lines:
                counts["skipped"] += 1
                continue
            name = f"{prefix}_{image.stem}"
            for sub in ("images", "labels"):
                (out / sub / split).mkdir(parents=True, exist_ok=True)
            shutil.copy(image, out / "images" / split / f"{name}{image.suffix.lower()}")
            (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + "\n")
            counts["images"] += 1
            counts["watches"] += len(lines)
    write_yaml(out)
    return counts


def _owner(groups, xy):
    for i, watch in enumerate(groups):
        if watch.box is not None and np.all(xy >= watch.box[:2]) and np.all(xy <= watch.box[2:]):
            return i
    centers = [((w.box[:2] + w.box[2:]) / 2) if w.box is not None else np.zeros(2) for w in groups]
    return int(np.argmin([np.linalg.norm(np.subtract(xy, c)) for c in centers]))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=["detect", "pose"])
    parser.add_argument("source", help="folder ekspor Roboflow (berisi data.yaml, train/, valid/)")
    parser.add_argument("out", help="folder keluaran format proyek ini")
    parser.add_argument("--map", help="pemetaan kelas atau keypoint, misalnya a=center,b=hour")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    args = parser.parse_args()
    if not (args.map or args.preset):
        parser.error("Isi --map atau --preset")
    mapping = parse_map(args.map or PRESETS[args.preset])
    print(convert(args.kind, args.source, args.out, mapping))


if __name__ == "__main__":
    main()
