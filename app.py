from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             ConfusionMatrixDisplay, silhouette_score)
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).parent
FITUR = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

st.set_page_config(page_title="Smart ML", page_icon="🌿", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1200px; padding-top: 3rem;}
[data-testid="stSidebar"] {background: #17211D; border-right: 1px solid #2A3A33;}
[data-testid="stSidebar"] [role="radiogroup"] {width: 100%;}
[data-testid="stSidebar"] [role="radiogroup"] label {
    width: 100%; padding: 10px 12px; border-radius: 10px;
    border-left: 3px solid transparent;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #22322B; border-left-color: #3FB68B;}
.judul {border-bottom: 2px solid #3FB68B; margin-bottom: 1.5rem;}
[class*="st-key-kartu"] {
    background: #17211D; border: 1px solid #2A3A33;
    border-radius: 16px; padding: 24px;}
.stButton button, .stDownloadButton button {border-radius: 8px;}
</style>
""", unsafe_allow_html=True)
plt.style.use("dark_background")
plt.rcParams.update({"figure.facecolor": "#17211D", "axes.facecolor": "#17211D"})


@st.cache_resource
def muat_model():
    return joblib.load(FOLDER / "model_dry_bean.pkl")


def judul(teks, ket):
    st.markdown(f'<div class="judul"><h1>{teks}</h1><p>{ket}</p></div>',
                unsafe_allow_html=True)


def simpan_riwayat(jenis, isi):
    waktu = pd.Timestamp.now().strftime("%d-%m-%Y %H:%M:%S")
    st.session_state.setdefault(jenis, []).append({"Waktu": waktu, **isi})


def isi_form(nilai):
    for f, v in nilai.items():
        st.session_state[f"in_{f}"] = None if v is None else float(v)


def pilih_split():
    st.session_state["split"] = st.session_state.get("split", "80:20")
    return st.selectbox("Split (latih:uji)", ["80:20", "70:30", "60:40"],
                        key="split")


def beranda():
    judul("Beranda", "Segmentasi pelanggan grosir dan klasifikasi jenis kacang.")
    for kolom, (label, nilai) in zip(st.columns(3), [
            ("Pelanggan", "440"), ("Data Dry Bean", "13.543"),
            ("Jenis kacang", "7")]):
        kolom.metric(label, nilai, border=True)
    with st.container(key="kartu_anggota"):
        st.subheader("Anggota kelompok")
        st.table(pd.DataFrame({
            "Nama": ["Chelsea Junior P", "Wildanul Ikhsan", "Mohammad Mahfudin"],
            "Peran": ["Clustering", "Classification", "Aplikasi"]}))


def clustering():
    judul("Clustering Pelanggan",
          "Agglomerative pada data Wholesale Customers. Tanpa noise.")
    data = joblib.load(FOLDER / "cluster_wholesale.pkl")["data"]
    x = data[FITUR]
    k = st.slider("Jumlah cluster", 2, 6, 2)
    metode = st.selectbox("Metode linkage",
                          ["ward", "complete", "average", "single"])
    scaler = StandardScaler()
    xs = scaler.fit_transform(np.log1p(x))
    data["Cluster"] = AgglomerativeClustering(
        n_clusters=k, linkage=metode).fit_predict(xs)
    skor = silhouette_score(xs, data["Cluster"])

    a, b, c = st.columns(3)
    a.metric("Jumlah data", len(data), border=True)
    b.metric("Jumlah cluster", k, border=True)
    c.metric("Silhouette Score", f"{skor:.3f}", border=True)
    if st.button("Simpan hasil ke riwayat", type="primary"):
        simpan_riwayat("riwayat_clustering",
                       {"Linkage": metode, "k": k,
                        "Silhouette": round(float(skor), 3)})
        st.toast("Hasil disimpan")

    t1, t2, t3, t4 = st.tabs(["Hasil", "Karakteristik", "Parameter",
                              "Pelanggan baru"])
    with t1:
        p = PCA(n_components=2).fit_transform(xs)
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.scatterplot(x=p[:, 0], y=p[:, 1], hue=data["Cluster"],
                        palette="Set2", ax=ax)
        ax.set(xlabel="PC1", ylabel="PC2")
        st.pyplot(fig)
        st.dataframe(data, hide_index=True)
        st.download_button("Unduh hasil", data.to_csv(index=False), "cluster.csv")
    with t2:
        profil = data.groupby("Cluster")[FITUR].median()
        for i, baris in profil.iterrows():
            tinggi = ", ".join(baris[baris > x.median()].index) or "tidak ada"
            st.write(f"**Cluster {i}** ({(data['Cluster'] == i).sum()} pelanggan), "
                     f"di atas median: {tinggi}")
        st.bar_chart(profil.T, stack=False)
    with t3:
        st.line_chart(pd.Series({
            n: silhouette_score(
                xs, AgglomerativeClustering(
                    n_clusters=n, linkage=metode).fit_predict(xs))
            for n in range(2, 11)}))
        fig, ax = plt.subplots(figsize=(12, 4))
        dendrogram(linkage(xs, method=metode), truncate_mode="lastp", p=30, ax=ax)
        ax.set_title(f"Dendrogram ({metode})")
        st.pyplot(fig)
    with t4:
        kiri, kanan = st.columns([3, 2])
        with kiri.container(key="kartu_pelanggan"):
            st.subheader("Data Pengeluaran")
            kol = st.columns(2)
            nilai = {f: kol[i % 2].number_input(f, min_value=0,
                                                value=int(x[f].median()))
                     for i, f in enumerate(FITUR)}
            klik = st.button("Tentukan Cluster", type="primary")
        with kanan.container(key="kartu_hasil_cluster"):
            st.subheader("Hasil Penugasan")
            st.caption("Pusat cluster terdekat, bukan prediksi Agglomerative.")
            if klik:
                baru = scaler.transform(np.log1p(pd.DataFrame([nilai])))
                pusat = pd.DataFrame(xs).groupby(data["Cluster"].values).mean()
                jarak = np.linalg.norm(pusat.values - baru, axis=1)
                st.metric("Cluster terdekat", int(pusat.index[jarak.argmin()]))


def klasifikasi():
    judul("Klasifikasi Dry Bean",
          "Kenali jenis kacang dari 16 fitur dengan Gradient Boosting.")
    split = pilih_split()
    model, x_test, y_test = muat_model()[split]
    fitur = list(x_test.columns)
    for f in fitur:
        st.session_state.setdefault(f"in_{f}", float(x_test[f].iloc[0]))

    kiri, kanan = st.columns([3, 2])
    with kiri.container(key="kartu_form"):
        st.subheader("Data Bentuk Kacang")
        st.caption("Isi 16 kolom atau pilih contoh dari data uji.")
        tombol = st.columns(4)
        for i, kelas in enumerate(model.classes_):
            contoh = x_test[y_test == kelas].iloc[0].to_dict()
            tombol[i % 4].button(kelas, on_click=isi_form, args=(contoh,),
                                 width="stretch")
        st.divider()
        kol = st.columns(2)
        nilai = {f: kol[i % 2].number_input(f, key=f"in_{f}", format="%.6f")
                 for i, f in enumerate(fitur)}
        a, b = st.columns(2)
        klik = a.button("Prediksi Jenis Kacang", type="primary", width="stretch")
        b.button("Kosongkan", on_click=isi_form,
                 args=(dict.fromkeys(fitur),), width="stretch")

    with kanan.container(key="kartu_hasil"):
        st.subheader("Hasil Prediksi")
        st.divider()
        if not klik:
            st.write("Isi formulir lalu tekan **Prediksi Jenis Kacang**.")
        elif any(v is None for v in nilai.values()):
            st.error("Semua fitur harus diisi.")
        else:
            proba = pd.Series(model.predict_proba(pd.DataFrame([nilai]))[0],
                              index=model.classes_)
            st.metric("Jenis kacang", proba.idxmax())
            st.caption(f"Probabilitas {proba.max():.2%}")
            st.bar_chart(proba, horizontal=True)
            simpan_riwayat("riwayat_klasifikasi", {
                "Split": split, "Prediksi": proba.idxmax(),
                "Probabilitas": f"{proba.max():.2%}", **nilai})


def riwayat():
    judul("Riwayat Aktivitas", "Tersimpan selama sesi, hilang jika di-refresh.")
    for nama, jenis in [("Clustering", "riwayat_clustering"),
                        ("Klasifikasi", "riwayat_klasifikasi")]:
        with st.container(key=f"kartu_{jenis}"):
            st.subheader(nama)
            if not st.session_state.get(jenis):
                st.caption("Belum ada riwayat.")
                continue
            tabel = pd.DataFrame(st.session_state[jenis])
            st.dataframe(tabel, hide_index=True)
            st.download_button("Unduh", tabel.to_csv(index=False),
                               f"{jenis}.csv", key=f"unduh_{jenis}")
            st.button("Hapus", key=f"hapus_{jenis}",
                      on_click=st.session_state.pop, args=(jenis, None))


def evaluasi():
    judul("Evaluasi Model", "Evaluasi klasifikasi dan clustering.")
    bagian_klas, bagian_clus = st.tabs(["Klasifikasi", "Clustering"])

    with bagian_klas:
        split = pilih_split()
        model, x_test, y_test = muat_model()[split]
        pred = model.predict(x_test)

        a, b, c = st.columns(3)
        a.metric("Accuracy", f"{accuracy_score(y_test, pred):.2%}", border=True)
        b.metric("F1 Macro", f"{f1_score(y_test, pred, average='macro'):.2%}",
                 border=True)
        c.metric("Salah prediksi", int((pred != y_test).sum()), border=True)

        t1, t2, t3 = st.tabs(["Grafik", "Laporan", "Prediksi batch"])
        with t1:
            kiri, kanan = st.columns(2)
            fig, ax = plt.subplots(figsize=(7, 6))
            ConfusionMatrixDisplay.from_predictions(
                y_test, pred, ax=ax, xticks_rotation=45,
                cmap="viridis", colorbar=False)
            kiri.pyplot(fig)
            kanan.bar_chart(
                pd.Series(model.feature_importances_, index=x_test.columns),
                horizontal=True, height=450)
        with t2:
            lap = classification_report(y_test, pred, output_dict=True)
            lap.pop("accuracy")
            st.dataframe(pd.DataFrame(lap).T.round(3))
        with t3:
            hasil = x_test.assign(Asli=y_test, Prediksi=pred)
            if st.toggle("Tampilkan yang salah saja"):
                hasil = hasil[hasil["Asli"] != hasil["Prediksi"]]
            st.dataframe(hasil)
            st.download_button("Unduh hasil", hasil.to_csv(index=False),
                               "prediksi.csv")

    with bagian_clus:
        data = joblib.load(FOLDER / "cluster_wholesale.pkl")["data"]
        xs = StandardScaler().fit_transform(np.log1p(data[FITUR]))
        k = st.slider("Jumlah cluster", 2, 6, 2, key="k_evaluasi")
        metode_list = ["ward", "complete", "average", "single"]

        baris, label_metode = [], {}
        for metode in metode_list:
            label = AgglomerativeClustering(
                n_clusters=k, linkage=metode).fit_predict(xs)
            label_metode[metode] = label
            jumlah = np.bincount(label)
            baris.append({"Metode": metode,
                          "Silhouette": silhouette_score(xs, label),
                          "Anggota terkecil": int(jumlah.min()),
                          "Anggota tiap cluster": ", ".join(map(str, jumlah))})
        tabel = pd.DataFrame(baris)

        c1, c2 = st.tabs(["Perbandingan", "Visualisasi"])
        with c1:
            st.dataframe(tabel.round(3), hide_index=True)
            st.bar_chart(tabel, x="Metode", y="Silhouette")
        with c2:
            p = PCA(n_components=2).fit_transform(xs)
            fig, axes = plt.subplots(2, 2, figsize=(12, 9))
            for ax, metode in zip(axes.flat, metode_list):
                sns.scatterplot(x=p[:, 0], y=p[:, 1], hue=label_metode[metode],
                                palette="Set2", ax=ax)
                ax.set(title=metode, xlabel="PC1", ylabel="PC2")
            plt.tight_layout()
            st.pyplot(fig)


MENU = {
    "01 · Beranda": (beranda, "Ringkasan"),
    "02 · Clustering": (clustering, "Agglomerative"),
    "03 · Klasifikasi": (klasifikasi, "Gradient Boosting"),
    "04 · Riwayat": (riwayat, "Sesi ini"),
    "05 · Evaluasi Model": (evaluasi, "Metrik & grafik"),
}
with st.sidebar:
    st.header("Smart ML Dashboard")
    pilihan = st.radio("Menu", list(MENU),
                       captions=[v[1] for v in MENU.values()])
    st.divider()
    st.markdown("**Status Model**")
    for nama, file in [("Agglomerative (data)", "cluster_wholesale.pkl"),
                       ("Gradient Boosting", "model_dry_bean.pkl")]:
        status = (":green-badge[Siap]" if (FOLDER / file).exists()
                  else ":red-badge[Belum ada]")
        st.markdown(f"{nama} {status}")
MENU[pilihan][0]()