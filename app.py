import html
import io
import os
import re
import warnings

import gradio as gr
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.metrics import classification_report, confusion_matrix

matplotlib.use("Agg")
warnings.filterwarnings("ignore", category=DeprecationWarning)

art = joblib.load("artifacts.joblib")
df = art["df"]
y_test = art["y_test"]
pred_eval = art["pred_eval"]
df_hasil_holdout = art["df_hasil_holdout"]
df_kfold_all = art["df_kfold_all"]
df_detail = art["df_detail"]
fitur = art["fitur"]
selisih_skor = art["selisih_skor"]
top_spam_idx = art["top_spam_idx"]
top_ham_idx = art["top_ham_idx"]
nb_final = art["nb_final"]
vec_final = art["vec_final"]

stemmer = StemmerFactory().create_stemmer()


def preprocess_indo(teks):
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\.\S+", " url ", teks)
    teks = re.sub(r"\d+", " angka ", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return stemmer.stem(teks)


rep = classification_report(y_test, pred_eval, output_dict=True)
metrik = {
    "Accuracy": rep["accuracy"],
    "Precision (Spam)": rep["spam"]["precision"],
    "Recall (Spam)": rep["spam"]["recall"],
    "F1-Score (Spam)": rep["spam"]["f1-score"],
}

cm_raw = confusion_matrix(y_test, pred_eval, labels=["ham", "spam"])
cm = pd.DataFrame(
    cm_raw,
    index=["Aktual: ham", "Aktual: spam"],
    columns=["Prediksi: ham", "Prediksi: spam"],
)
cm.reset_index(inplace=True)
cm.rename(columns={"index": ""}, inplace=True)

tbl_holdout = df_hasil_holdout.copy()
tbl_kfold = df_kfold_all.copy()
tbl_fold10 = df_detail.copy()


def buat_grafik_png():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(
        data=df_kfold_all,
        x="Model",
        y="Mean Accuracy",
        hue="Nilai K (Fold)",
        palette="viridis",
        ax=ax,
    )
    ax.set_ylim(0.90, 1.00)
    ax.set_title("Rata-Rata Akurasi pada 3-Fold, 5-Fold, dan 10-Fold")
    ax.set_ylabel("Rata-Rata Akurasi")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf)


grafik_kfold_img = buat_grafik_png()


def df_fitur(idx):
    return pd.DataFrame({
        "Fitur": fitur[idx],
        "Skor Log-Prob (spam - ham)": np.round(selisih_skor[idx], 3),
    })


tbl_top_spam = df_fitur(top_spam_idx)
tbl_top_ham = df_fitur(top_ham_idx)
idx_spam = list(nb_final.classes_).index("spam")


def prediksi(sms):
    if not sms or not sms.strip():
        return '<div class="kosong">Ketik atau pilih contoh SMS, lalu tekan Prediksi.</div>'

    bersih = preprocess_indo(sms)
    x = vec_final.transform([bersih])
    p_spam = float(nb_final.predict_proba(x)[0][idx_spam])
    label = nb_final.predict(x)[0]
    yakin = max(p_spam, 1 - p_spam) * 100
    kelas = "spam" if label == "spam" else "ham"

    nz = x.nonzero()[1]
    kontrib = sorted(
        ((fitur[i], x[0, i] * selisih_skor[i]) for i in nz),
        key=lambda t: abs(t[1]),
        reverse=True,
    )[:6]
    chips = "".join(
        f'<span class="chip {"spam" if v > 0 else "ham"}">{html.escape(k)} '
        f"<b>{v:+.2f}</b></span>"
        for k, v in kontrib
    ) or '<span class="kartu-sub">Tidak ada fitur yang dikenali model.</span>'

    return f"""
    <div class="kartu">
      <div class="kartu-atas">
        <div>
          <div class="kartu-judul">Hasil klasifikasi</div>
          <div class="kartu-sub">Sastrawi + TF-IDF Trigram + Multinomial Naive Bayes</div>
        </div>
        <span class="badge {kelas}">{label.upper()}</span>
      </div>
      <div class="bar"><div class="isi {kelas}" style="width:{yakin:.1f}%"></div></div>
      <div class="kartu-sub">
        Keyakinan model: {yakin:.1f}% &nbsp;|&nbsp;
        P(spam) = {p_spam:.3f} &nbsp;|&nbsp; P(ham) = {1 - p_spam:.3f}
      </div>
    </div>
    <div class="kartu">
      <div class="kartu-judul">Teks setelah preprocessing</div>
      <div class="kartu-sub" style="margin:6px 0 12px;opacity:.9">{html.escape(bersih) or "(kosong)"}</div>
      <div class="kartu-judul">Fitur paling berpengaruh</div>
      <div class="kartu-sub" style="margin-bottom:8px">Merah mendorong ke spam, hijau mendorong ke ham</div>
      <div class="chips-wrap">{chips}</div>
    </div>
    """


isi_metrik = "".join(
    f'<div class="metrik"><div class="angka">{v:.3f}</div><div class="kartu-sub">{k}</div></div>'
    for k, v in metrik.items()
)
html_metrik = (
    f'<div class="kartu"><div class="kartu-judul">Sastrawi + TF-IDF Trigram (1,3) + '
    f'Multinomial NB (alpha=0.5)</div><div class="grid4">{isi_metrik}</div></div>'
)
html_data = (
    f'<div class="kartu"><div class="kartu-judul">Dataset</div>'
    f'<div class="kartu-sub">{df.shape[0]} pesan bersih '
    f'({(df["Kategori"] == "spam").sum()} spam, {(df["Kategori"] == "ham").sum()} ham) '
    f"| {len(fitur)} fitur TF-IDF | data uji {len(y_test)} pesan</div></div>"
)

CSS = """
.gradio-container {max-width: 1000px !important; margin: 0 auto !important;}
.hero {padding: 28px 30px; border-radius: 18px; color: #fff; margin-bottom: 12px;
       background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);}
.hero h1 {margin: 0 0 6px; font-size: 26px; font-weight: 700; color: #fff;}
.hero p {margin: 0; opacity: .92; font-size: 14px;}
.grid4 {display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px;}
.kartu {border: 1px solid rgba(148,163,184,.35); border-radius: 14px; padding: 16px 18px;
        background: rgba(248,250,252,.9); margin-bottom: 14px;}
.kartu-atas {display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;}
.kartu-judul {font-weight: 600; font-size: 15px; color: #0f172a;}
.kartu-sub {font-size: 12.5px; color: #475569;}
.badge {padding: 5px 14px; border-radius: 999px; font-weight: 700; font-size: 13px; letter-spacing: .5px;}
.badge.spam {background: rgba(239,68,68,.15); color: #dc2626;}
.badge.ham {background: rgba(34,197,94,.16); color: #15803d;}
.chips-wrap {display: flex; flex-wrap: wrap; gap: 6px;}
.chip {display: inline-flex; gap: 5px; align-items: center; padding: 4px 10px; border-radius: 999px; font-size: 12.5px;}
.chip.spam {background: rgba(239,68,68,.15); color: #dc2626;}
.chip.ham {background: rgba(34,197,94,.16); color: #15803d;}
.bar {height: 8px; border-radius: 99px; background: #e2e8f0; overflow: hidden; margin-bottom: 8px;}
.bar .isi {height: 100%; border-radius: 99px;}
.bar .isi.spam {background: #ef4444;} .bar .isi.ham {background: #22c55e;}
.metrik {text-align: center; padding: 10px 4px; border-radius: 10px; background: #fff; border: 1px solid #e2e8f0;}
.angka {font-size: 22px; font-weight: 700; color: #4f46e5;}
.kosong {padding: 40px 16px; text-align: center; color: #64748b; border: 1px dashed #cbd5e1; border-radius: 14px;}
@media (max-width: 640px) {.grid4 {grid-template-columns: repeat(2, 1fr);}}
"""

tema = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

contoh = [
    ["Selamat nomor Anda terpilih mendapatkan hadiah tunai 50 juta klik bit.ly/klaim"],
    ["Plg Yth, bonus pulsa gratis utk anda, segera klaim"],
    ["Besok jadi kumpul jam 10 di ruang lab untuk bahas revisi laporan?"],
    ["Iya ih ko sedih sih gtau kapan lg ke bandung"],
]

with gr.Blocks() as demo:
    gr.HTML(f"<style>{CSS}</style>")
    gr.HTML(
        '<div class="hero"><h1>Klasifikasi SMS Spam Berbahasa Indonesia</h1>'
        "<p>Preprocessing Sastrawi + TF-IDF Trigram + Naive Bayes - deteksi SMS spam atau ham</p></div>"
    )
    with gr.Tabs():
        with gr.Tab("Coba SMS"):
            with gr.Row():
                with gr.Column(scale=5):
                    inp = gr.Textbox(
                        label="Isi SMS",
                        placeholder="Ketik atau tempel SMS di sini...",
                        lines=5,
                    )
                    with gr.Row():
                        tombol = gr.Button("Prediksi", variant="primary")
                        hapus = gr.Button("Hapus")
                    gr.Examples(examples=contoh, inputs=inp, label="Contoh SMS")
                with gr.Column(scale=6):
                    out = gr.HTML(prediksi(""))
            tombol.click(prediksi, inp, out)
            inp.submit(prediksi, inp, out)
            hapus.click(lambda: ("", prediksi("")), None, [inp, out])

        with gr.Tab("Evaluasi Hold-out"):
            gr.HTML(html_data)
            gr.Markdown(
                "Hasil evaluasi hold-out model TF-IDF Trigram (1,3) pada data uji "
                "(20% data, stratified, random_state = 42)."
            )
            gr.HTML(html_metrik)
            gr.Markdown("**Matriks konfusi**")
            gr.Dataframe(cm, interactive=False)
            gr.Markdown("**Perbandingan 4 skenario model (hold-out 80:20)**")
            gr.Dataframe(tbl_holdout, interactive=False)

        with gr.Tab("Cross-Validation"):
            gr.Markdown("**Rekap performa multi K-Fold (k = 3, 5, 10)**")
            gr.Dataframe(tbl_kfold, interactive=False)
            gr.Image(
                value=grafik_kfold_img,
                label="Rata-Rata Akurasi Cross-Validation",
                interactive=False,
            )
            gr.Markdown("**Rincian tiap lipatan: TF-IDF Trigram (10-Fold)**")
            gr.Dataframe(tbl_fold10, interactive=False)

        with gr.Tab("Fitur Paling Berpengaruh"):
            gr.Markdown(
                "Skor = selisih log-probabilitas fitur pada kelas spam dan ham "
                "(positif cenderung spam, negatif cenderung ham)."
            )
            with gr.Row():
                with gr.Column():
                    gr.Markdown("**15 fitur penciri SPAM**")
                    gr.Dataframe(tbl_top_spam, interactive=False)
                with gr.Column():
                    gr.Markdown("**15 fitur penciri HAM**")
                    gr.Dataframe(tbl_top_ham, interactive=False)

port = int(os.environ.get("PORT", 7860))
try:
    demo.launch(server_name="0.0.0.0", server_port=port, share=False, theme=tema, css=CSS)
except TypeError:
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)