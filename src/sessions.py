"""Simpan hasil tiap rekaman sebagai JSON lokal, satu file per sesi."""
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Session:
    watch: str
    t_mid: float  # waktu Unix tengah rekaman, menurut acuan
    offset_s: float
    sigma_offset: float
    label: str
    warnings: list[str] = field(default_factory=list)
    full_offset_s: float | None = None  # selisih lengkap dari jarum jam dan menit (model AI)


def save_session(session: Session, root) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", session.watch.lower()).strip("-")[:40]
    digest = hashlib.sha1(session.watch.encode("utf8")).hexdigest()[:8]
    path = root / f"{slug}-{digest}-{session.t_mid:.0f}.json"
    path.write_text(json.dumps(asdict(session), ensure_ascii=False, indent=2), encoding="utf8")
    return path


def list_watches(root) -> list[str]:
    return sorted({s.watch for s in _read_all(root)})


def load_sessions(watch, root) -> list[Session]:
    return sorted((s for s in _read_all(root) if s.watch == watch), key=lambda s: s.t_mid)


def _read_all(root):
    for path in Path(root).glob("*.json"):
        try:
            yield Session(**json.loads(path.read_text(encoding="utf8")))
        except (ValueError, TypeError):
            continue  # file rusak tidak boleh menghalangi sesi lain
