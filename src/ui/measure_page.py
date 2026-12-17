import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from analysis.metrics import error_amplitude
from capture.camera import CameraClip, record_camera
from capture.source import VideoError, VideoFileSource
from pipeline import MeasurementRejected, measure, measure_with_fallback, propose_dial
from reference.live import NtpLiveReference
from reference.ntp import NtpSync, NtpUnavailable
from sessions import Session, save_session
from ui.charts import error_chart, residual_chart
from ui.format import number, signed
from ui.state import current_sync, sessions_dir
from vision.dial import UNKNOWN_TWELVE_SIGMA_DEG, Dial, dial_from_clicks, snap_twelve

VIDEO_TYPES = ["mp4", "mov", "m4v", "avi", "mkv", "webm"]
LIVE_SECONDS = 60
PREVIEW_WIDTH = 900
CLICK_STEPS = ("pusat jam (poros jarum)", "tepi dial", "angka 12")


@dataclass(frozen=True)
class Clip:
    key: str
    path: Path
    live: tuple[NtpSync, CameraClip] | None = None


def render():
    st.title("Ukur")
    kind = st.radio("Sumber video", ["Upload video", "Path file", "Kamera live"], horizontal=True)
    clip = {"Upload video": _uploaded, "Path file": _from_path, "Kamera live": _live}[kind]()
    if clip is None:
        return
    try:
        source = VideoFileSource(clip.path)
        _load_clip(clip, source)
    except VideoError as error:
        st.error(str(error))
        return

    _edit_dial()
    dial = st.session_state["dial"]
    if dial is None:
        return
    if st.button("Ukur jam ini", type="primary"):
        st.session_state["result"] = None
        with st.spinner("Membaca kode waktu dan jarum detik. Ini bisa memakan waktu "
                        "sekitar satu menit."):
            try:
                st.session_state["result"] = _measure(clip, source, dial)
            except (MeasurementRejected, VideoError) as error:
                st.error(str(error))
    if st.session_state["result"]:
        _show_result(st.session_state["result"])


def _uploaded() -> Clip | None:
    file = st.file_uploader("Video jam dan kode waktu", type=VIDEO_TYPES)
    if file is None:
        st.info("Belum ada video. Rekam jam di samping halaman Kode Waktu, lalu upload di sini.")
        return None
    key = f"upload-{file.file_id}"
    saved = st.session_state.get("upload")
    if saved is None or saved.key != key:
        if saved:
            saved.path.unlink(missing_ok=True)
        path = _work_dir() / f"upload{Path(file.name).suffix.lower()}"
        with open(path, "wb") as target:
            shutil.copyfileobj(file, target)
        saved = st.session_state["upload"] = Clip(key, path)
    return saved


def _from_path() -> Clip | None:
    text = st.text_input("Lokasi file video di laptop ini").strip().strip('"')
    if not text:
        return None
    path = Path(text)
    modified = path.stat().st_mtime if path.is_file() else 0
    return Clip(f"path-{path}-{modified}", path)


def _live() -> Clip | None:
    st.write("Arahkan kamera ke jam. Waktu NTP diberikan langsung oleh laptop, "
             "jadi kode waktu tidak perlu terlihat.")
    index = st.number_input("Nomor kamera", 0, 10, 0)
    if st.button(f"Rekam {LIVE_SECONDS} detik"):
        try:
            sync = current_sync()
            bar = st.progress(0.0, "Merekam")
            count = st.session_state.get("live_count", 0) + 1
            recorded = record_camera(int(index), LIVE_SECONDS, _work_dir() / f"live{count}.mp4",
                                     on_progress=lambda part: bar.progress(part, "Merekam"))
            bar.empty()
            st.session_state["live_count"] = count
            st.session_state["live"] = Clip(f"live-{count}", recorded.path, (sync, recorded))
        except (VideoError, NtpUnavailable) as error:
            st.error(str(error))
    return st.session_state.get("live")


def _work_dir() -> Path:
    if "work_dir" not in st.session_state:
        st.session_state["work_dir"] = Path(tempfile.mkdtemp(prefix="akurasi-jam-"))
    return st.session_state["work_dir"]


def _load_clip(clip, source):
    if st.session_state.get("clip_key") == clip.key:
        return
    with st.spinner("Mencari dial jam"):
        st.session_state["frame"] = next(iter(source)).image
        st.session_state["dial"] = propose_dial(source)
    st.session_state["clip_key"] = clip.key
    _dial_changed()


def _dial_changed():
    """Kunci widget baru membuat nilai dan klik lama tidak terbawa."""
    st.session_state["dial_version"] = st.session_state.get("dial_version", 0) + 1
    st.session_state["clicks"] = []
    st.session_state["result"] = None


def _edit_dial():
    frame, dial = st.session_state["frame"], st.session_state["dial"]
    if dial is None:
        st.warning("Dial tidak ditemukan otomatis. Tandai posisinya di bawah ini.")
    else:
        st.subheader("Periksa posisi dial")
        st.write("Lingkaran harus mengikuti tepi dial, dan garis harus mengarah ke angka 12.")
        left, _ = st.columns([2, 1])
        left.image(_overlay(frame, dial), channels="BGR", width="stretch")
    with st.expander("Koreksi posisi dial", expanded=dial is None):
        _dial_clicks(frame)
        _dial_numbers(frame, dial)


def _dial_clicks(frame):
    clicks = st.session_state["clicks"]
    version = st.session_state["dial_version"]
    st.write(f"Klik {len(clicks) + 1} dari 3: **{CLICK_STEPS[len(clicks)]}**")
    preview = _shrink(frame)
    for x, y in clicks:
        scale = preview.shape[1] / frame.shape[1]
        cv2.circle(preview, (round(x * scale), round(y * scale)), 6, (224, 125, 37), -1)
    value = streamlit_image_coordinates(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), width="stretch",
                                        cursor="crosshair", key=f"click-{version}-{len(clicks)}")
    if not value or not value.get("width"):
        return
    clicks.append((value["x"] * frame.shape[1] / value["width"],
                   value["y"] * frame.shape[0] / value["height"]))
    if len(clicks) == 3:
        dial = dial_from_clicks(*clicks)
        if dial.r >= 20:
            st.session_state["dial"] = snap_twelve(frame, dial)
        _dial_changed()
    st.rerun()


def _dial_numbers(frame, dial):
    height, width = frame.shape[:2]
    shown = dial or Dial(width / 2, height / 2, min(height, width) / 4)
    version = st.session_state["dial_version"]
    with st.form(f"dial-{version}"):
        st.write("Atau isi angkanya (piksel dan derajat):")
        columns = st.columns(4)
        fields = (("Pusat X", shown.cx), ("Pusat Y", shown.cy), ("Radius", shown.r),
                  ("Arah angka 12", shown.theta12_deg))
        values = [column.number_input(label, value=float(round(value, 1)), step=1.0, format="%.1f")
                  for column, (label, value) in zip(columns, fields)]
        if st.form_submit_button("Pakai posisi ini"):
            if values[2] < 20:
                st.error("Radius minimal 20 piksel.")
                return
            # Arah 12 yang diketik sendiri dihormati; selain itu dicocokkan ulang ke indeks jam.
            edited = Dial(*values, UNKNOWN_TWELVE_SIGMA_DEG)
            typed_angle = values[3] != round(shown.theta12_deg, 1)
            st.session_state["dial"] = edited if typed_angle else snap_twelve(frame, edited)
            _dial_changed()
            st.rerun()


def _shrink(frame):
    scale = min(1.0, PREVIEW_WIDTH / frame.shape[1])
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _overlay(frame, dial):
    image = _shrink(frame)
    scale = image.shape[1] / frame.shape[1]
    center = (round(dial.cx * scale), round(dial.cy * scale))
    angle = np.radians(dial.theta12_deg)
    tip = (round((dial.cx + np.sin(angle) * dial.r) * scale),
           round((dial.cy - np.cos(angle) * dial.r) * scale))
    for color, width in (((255, 255, 255), 5), ((224, 125, 37), 2)):
        cv2.circle(image, center, round(dial.r * scale), color, width, cv2.LINE_AA)
        cv2.line(image, center, tip, color, width, cv2.LINE_AA)
    return image


def _measure(clip, source, dial):
    if clip.live:
        sync, recorded = clip.live
        return measure(source, NtpLiveReference(sync, recorded.wall_times), dial)
    return measure_with_fallback(source, dial)


def _show_result(m):
    st.subheader("Hasil rekaman ini")
    offset, rate = st.columns(2)
    if m.offset_s is None:
        offset.metric("Selisih terhadap NTP", "tidak diketahui")
    else:
        offset.metric("Selisih terhadap NTP",
                      f"{signed(m.offset_s, 2)} ± {number(2 * m.sigma_offset, 2)} detik")
    if m.full_offset_s is not None and abs(m.full_offset_s) >= 30:
        offset.caption(f"Selisih lengkap dari jarum jam dan menit: {signed(m.full_offset_s, 2)} "
                       "detik")
    rate.metric("Laju, estimasi kasar dari satu rekaman",
                f"{signed(m.fit.rate_s_per_day)} ± {number(2 * m.fit.sigma_rate)} s/d")
    st.caption(f"Acuan: {m.times.label}. Jarum terbaca di {m.track.read_fraction:.0%} frame. "
               f"R² {number(m.fit.r2, 6)}, amplitudo error "
               f"{number(error_amplitude(m.errors), 2)} detik. "
               "Tanda + berarti jam lebih cepat. Rentang ± adalah 2 sigma. Selisih jam mekanikal "
               "terbaca sampai 0,1 detik lebih lambat, karena jarumnya melompat per detak.")
    for warning in m.warnings:
        st.warning(warning)
    for note in m.notes:
        st.info(note)
    left, right = st.columns(2)
    left.pyplot(error_chart(m))
    right.pyplot(residual_chart(m))
    st.caption("Pola naik turun sekali per putaran berasal dari kamera yang miring atau pusat dial "
               "yang sedikit meleset. Pola itu sudah dipisahkan dari garis regresi.")

    st.subheader("Simpan sesi")
    st.write("Laju yang akurat dihitung dari dua sesi. Simpan sesi ini, lalu rekam jam yang "
             "sama beberapa jam lagi.")
    name = st.text_input("Nama jam", key="watch_name").strip()
    if st.button("Simpan sesi", disabled=not name or m.offset_s is None):
        save_session(Session(name, m.fit.t_mid, m.offset_s, m.sigma_offset, m.times.label,
                             m.warnings, m.full_offset_s),
                     sessions_dir())
        st.success(f"Sesi {name} tersimpan. Lihat di halaman Hasil.")
