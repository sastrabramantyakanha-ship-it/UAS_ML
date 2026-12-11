"""UAS Pembelajaran Mesin 2026/2027 — Aplikasi Streamlit
Tab 1: Klasifikasi preferensi belajar (Felder–Silverman, sumbu Active–Reflective)
Tab 2: Regresi prediksi IPK (Felder–Silverman, 32 item)

"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
FEATURES = [f"fs_q{i:02d}" for i in range(1, 33)]

st.set_page_config(page_title="UAS ML — Preferensi Belajar & IPK", page_icon="🎓", layout="wide")


# ----------------------------------------------------------------- muat artefak
@st.cache_resource
def load_models():
    clf = joblib.load(BASE / "Model_klasifikasi.joblib")
    reg = joblib.load(BASE / "Model_regresi.joblib")
    return clf, reg


@st.cache_data
def load_items():
    m = pd.read_csv(BASE / "Mapping_fitur_FS.csv")
    return dict(zip(m["fitur"], m["teks_item"]))


@st.cache_data
def load_info(nama):
    p = BASE / nama
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


try:
    clf_model, reg_model = load_models()
    ITEMS = load_items()
except Exception as e:  
    st.error(f"Gagal memuat model atau data pendukung: {e}")
    st.stop()

GROUPS = [
    ("Active – Reflective", [(1, 4, "Sisi Active"), (5, 8, "Sisi Reflective")]),
    ("Sensing – Intuitive", [(9, 12, "Sisi Sensing"), (13, 16, "Sisi Intuitive")]),
    ("Visual – Verbal", [(17, 20, "Sisi Visual"), (21, 24, "Sisi Verbal")]),
    ("Sequential – Global", [(25, 28, "Sisi Sequential"), (29, 32, "Sisi Global")]),
]
SKALA = {1: "1 – Sangat tidak setuju", 2: "2 – Tidak setuju", 3: "3 – Netral",
         4: "4 – Setuju", 5: "5 – Sangat setuju"}

PENJELASAN = {
    "Active": "**Active** — kamu cenderung memahami materi lewat tindakan: mencoba langsung, berdiskusi, "
              "atau menjelaskan kepada orang lain. Skor sisi Active lebih tinggi daripada sisi Reflective.",
    "Reflective": "**Reflective** — kamu cenderung memahami materi dengan memikirkannya terlebih dahulu "
                  "secara mendalam dan mandiri sebelum berdiskusi atau mencoba. Skor sisi Reflective lebih tinggi.",
    "Setara": "**Setara** — skor sisi Active dan Reflective sama. Ini adalah kategori operasional khusus tugas "
              "(bukan tipe gaya belajar resmi): kecenderungannya seimbang, atau jawaban cenderung seragam.",
}


def render_inputs(prefix: str) -> dict:
    """Tampilkan 32 pertanyaan; mengembalikan {fs_qXX: 1..5}. Kunci widget dibedakan per tab."""
    answers = {}
    for judul, sisi_list in GROUPS:
        with st.expander(f"Pasangan dimensi: {judul}", expanded=(judul == GROUPS[0][0])):
            for a, b, label in sisi_list:
                st.markdown(f"**{label}** (pertanyaan {a}–{b})")
                for i in range(a, b + 1):
                    f = f"fs_q{i:02d}"
                    answers[f] = st.radio(
                        f"{i}. {ITEMS.get(f, f)}", options=list(SKALA), index=2, horizontal=True,
                        format_func=lambda v: SKALA[v].split(" – ")[0], key=f"{prefix}_{f}",
                        help="1 = Sangat tidak setuju … 5 = Sangat setuju")
    return answers


def to_frame(answers: dict) -> pd.DataFrame:
    # Pengodean identik dengan notebook: 32 kolom fs_q01..fs_q32 bernilai integer 1–5, urutan kolom tetap.
    return pd.DataFrame([{f: int(answers[f]) for f in FEATURES}])[FEATURES]


# ------------------------------------------------------------------ tampilan
st.title("🎓 Preferensi Belajar & Prediksi IPK")
st.caption("UAS Pembelajaran Mesin • Gasal 2026/2027 • Framework: Felder–Silverman (32 item Likert)")
st.info("Aplikasi ini **tidak meminta identitas** apa pun. Jawaban hanya diproses untuk menghasilkan prediksi pada sesi ini "
        "dan tidak disimpan.")
st.markdown("Nilai jawaban 1–5: **1** = sangat tidak setuju, **3** = netral, **5** = sangat setuju.")

tab_cls, tab_reg = st.tabs(["🧭 Klasifikasi", "📈 Regresi IPK"])

# ------------------------------------------------------------- tab klasifikasi
with tab_cls:
    st.subheader("Klasifikasi preferensi belajar — sumbu Active–Reflective")
    info = load_info("info_model_klasifikasi.json")
    st.write(f"**Framework:** Felder–Silverman  |  **Model:** {info.get('model', type(clf_model).__name__)}  |  "
             f"**Kelas:** {', '.join(clf_model.classes_)}")
    with st.form("form_klasifikasi"):
        ans_c = render_inputs("cls")
        submit_c = st.form_submit_button("Prediksi kategori", type="primary")

    if submit_c:
        x = to_frame(ans_c)
        label = clf_model.predict(x)[0]
        st.success(f"Kategori prediksi: **{label}**")
        st.markdown(PENJELASAN.get(label, ""))
        with st.expander("Informasi pembanding (skor jawabanmu pada sumbu Active–Reflective)"):
            sa = int(x[[f"fs_q{i:02d}" for i in range(1, 5)]].sum(axis=1).iloc[0])
            sr = int(x[[f"fs_q{i:02d}" for i in range(5, 9)]].sum(axis=1).iloc[0])
            st.write(f"Skor Active (pertanyaan 1–4): **{sa}** | Skor Reflective (pertanyaan 5–8): **{sr}** (rentang 4–20)")
            st.caption("Kategori di atas adalah keluaran model tersimpan. Model belajar meniru aturan skoring ini, "
                       "sehingga pada skor yang sangat berdekatan (terutama sekitar batas 'Setara') prediksinya bisa berbeda "
                       "dari aturan skoring.")
        st.caption("Catatan: label dihitung dari item yang sama dengan fitur model. Ini menilai kemampuan model meniru "
                   "aturan skoring, bukan membuktikan kebenaran teori gaya belajar. 'Setara' adalah kategori operasional tugas.")

# ----------------------------------------------------------------- tab regresi
with tab_reg:
    st.subheader("Prediksi IPK dari jawaban survei Felder–Silverman")
    info_r = load_info("info_model_regresi.json")
    st.warning("**Disclaimer:** hasil ini **bukan IPK resmi** dan **bukan jaminan akademik**. Prediksi dibuat dari model "
               "statistik sederhana dan tidak dapat dipakai untuk keputusan akademik apa pun.")
    if info_r:
        st.write(f"**Model:** {info_r.get('model')}  |  Evaluasi test set: MAE {info_r.get('mae_test', float('nan')):.3f}, "
                 f"RMSE {info_r.get('rmse_test', float('nan')):.3f}, R² {info_r.get('r2_test', float('nan')):.3f}")
        if info_r.get("r2_test", 1) <= 0.05:
            st.caption("Pada data evaluasi, model ini **tidak lebih baik daripada prediksi rerata IPK** (R² ≈ 0 atau negatif). "
                       "Prediksinya cenderung dekat rerata dan hanya bersifat demonstrasi, bukan estimasi yang andal.")
    with st.form("form_regresi"):
        ans_r = render_inputs("reg")
        submit_r = st.form_submit_button("Prediksi IPK", type="primary")

    if submit_r:
        x = to_frame(ans_r)
        ipk_pred = float(reg_model.predict(x)[0])
        if ipk_pred < 0 or ipk_pred > 4:
            st.error(f"⚠️ Prediksi model ({ipk_pred:.2f}) berada di luar rentang IPK yang valid (0–4). "
                     "Hasil ini tidak dapat dipercaya.")
        else:
            st.metric("IPK prediksi", f"{ipk_pred:.2f}", help="Skala 0–4. Bukan nilai resmi.")
            st.progress(min(max(ipk_pred / 4.0, 0.0), 1.0), text=f"{ipk_pred:.2f} dari 4,00")
        mae = info_r.get("mae_test")
        if mae:
            st.caption(f"Pada data uji, rata-rata selisih absolut prediksi terhadap IPK sebenarnya sekitar {mae:.2f} poin IPK.")
        st.caption("Model hanya memeriksa apakah jawaban survei membantu memperkirakan IPK pada data yang tersedia; "
                   "ini bukan bukti bahwa preferensi belajar menyebabkan IPK.")

st.divider()
st.caption("Model dimuat dari Model_klasifikasi.joblib dan Model_regresi.joblib (dilatih pada notebook A dan B).")
