import streamlit as st

from analysis.metrics import cosc_status, pair_rate
from sessions import list_watches, load_sessions
from ui.charts import offset_chart
from ui.format import local_time, number, signed
from ui.state import sessions_dir


def render():
    st.title("Hasil")
    watches = list_watches(sessions_dir())
    if not watches:
        st.info("Belum ada sesi tersimpan. Ukur sebuah video di halaman Ukur, lalu simpan.")
        return
    watch = st.selectbox("Jam", watches)
    sessions = load_sessions(watch, sessions_dir())
    last = sessions[-1]
    if len(sessions) == 1:
        st.metric("Selisih terhadap NTP", f"{signed(last.offset_s, 2)} detik")
        st.info("Rekam sekali lagi beberapa jam setelah sesi pertama untuk menghitung laju. "
                "Jarak 6 sampai 12 jam memberi hasil yang baik.")
        return

    def describe(i):
        return f"{local_time(sessions[i].t_mid)}  ({signed(sessions[i].offset_s, 2)} detik)"

    left, right = st.columns(2)
    choices = range(len(sessions))
    first = left.selectbox("Sesi awal", choices, index=0, format_func=describe)
    second = right.selectbox("Sesi akhir", choices, index=len(sessions) - 1, format_func=describe)
    if first == second:
        st.warning("Pilih dua sesi yang berbeda.")
        return
    a, b = sorted((sessions[first], sessions[second]), key=lambda s: s.t_mid)
    result = pair_rate(a.t_mid, a.offset_s, a.sigma_offset, b.t_mid, b.offset_s, b.sigma_offset,
                       a.full_offset_s, b.full_offset_s)

    rate, cosc, offset = st.columns(3)
    rate.metric("Laju", f"{signed(result.rate_s_per_day)} ± {number(result.u95)} s/d")
    cosc.metric("Rentang COSC (-4 sampai +6 s/d)",
                cosc_status(result.rate_s_per_day, result.u95))
    offset.metric("Selisih pada sesi akhir", f"{signed(b.offset_s, 2)} detik")
    st.caption(f"Jarak sesi {number(result.gap_days * 24)} jam. Acuan: {a.label}"
               + (f" dan {b.label}" if b.label != a.label else "")
               + ". Tanda + berarti jam lebih cepat. Status COSC di sini hanya perbandingan "
                 "angka, bukan sertifikasi.")
    for warning in result.warnings:
        st.warning(warning)
    for session in (a, b):
        for warning in session.warnings:
            st.warning(f"Sesi {local_time(session.t_mid)}: {warning}")

    chart, table = st.columns([3, 2])
    chart.pyplot(offset_chart(sessions))
    table.dataframe([{"Waktu": local_time(s.t_mid), "Selisih (detik)": signed(s.offset_s, 2),
                      "Acuan": s.label} for s in sessions], hide_index=True)
