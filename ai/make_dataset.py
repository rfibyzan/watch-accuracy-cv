"""Buat dataset keypoint sintetis dan, jika ada, gabungkan dengan dataset publik hasil konversi.

    python -m ai.make_dataset --out data/keypoints/synth --count 20000 --workers 8
    python -m ai.make_dataset --merge data/keypoints/all data/keypoints/synth data/public/watchhands
"""
import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ai.synth import write_dataset, write_yaml

CHUNK = 500


def build(out, count, seed=0, size=640, workers=1, backgrounds=None, val_fraction=0.1):
    """Dibagi per potongan dengan seed berbeda, supaya hasilnya sama berapa pun jumlah worker."""
    out = Path(out)
    chunks = [(out / f"part{i}", min(CHUNK, count - i * CHUNK), seed * 100_000 + i)
              for i in range((count + CHUNK - 1) // CHUNK)]
    jobs = [(str(path), n, s, size, val_fraction, backgrounds) for path, n, s in chunks]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(_write_part, jobs))
    else:
        for job in jobs:
            _write_part(job)
    times = ["file,time_s"]
    for path, _, _ in chunks:
        _move_into(path, out)
        times += (path / "time.csv").read_text().splitlines()[1:]
        shutil.rmtree(path)
    (out / "time.csv").write_text("\n".join(times) + "\n")
    return write_yaml(out)


def merge(out, sources):
    out = Path(out)
    for source in sources:
        for split in ("train", "val", "test"):
            for sub in ("images", "labels"):
                folder = Path(source) / sub / split
                if folder.is_dir():
                    target = out / sub / split
                    target.mkdir(parents=True, exist_ok=True)
                    for item in folder.iterdir():
                        shutil.copy(item, target / item.name)
    return write_yaml(out)


def _write_part(job):
    path, count, seed, size, val_fraction, backgrounds = job
    write_dataset(path, count, seed, size, val_fraction, backgrounds)


def _move_into(part, out):
    for sub in ("images", "labels"):
        for split_dir in (part / sub).iterdir():
            target = out / sub / split_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for item in split_dir.iterdir():
                item.rename(target / item.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=False)
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--backgrounds", help="folder foto latar (opsional)")
    parser.add_argument("--merge", nargs="+", metavar=("OUT", "SOURCE"),
                        help="gabungkan beberapa dataset ke OUT")
    args = parser.parse_args()
    if args.merge:
        print(merge(args.merge[0], args.merge[1:]))
    elif args.out:
        print(build(args.out, args.count, args.seed, args.size, args.workers, args.backgrounds))
    else:
        parser.error("Isi --out atau --merge")


if __name__ == "__main__":
    main()
