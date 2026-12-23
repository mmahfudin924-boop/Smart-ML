# Smart ML Dashboard

Proyek UAS Machine Learning: clustering pelanggan grosir dan klasifikasi jenis kacang dalam satu aplikasi Streamlit.

**Aplikasi online:** https://nama-app.streamlit.app

| Modul | Algoritma | Dataset |
|---|---|---|
| Clustering | Agglomerative (ward, complete, average, single) | Wholesale Customers, 440 data |
| Classification | Gradient Boosting | Dry Bean, 13.543 data tanpa duplikat |

## Struktur File
```
├── app.py
├── requirements.txt
├── README.md
├── model_dry_bean.pkl
├── cluster_wholesale.pkl
└── .streamlit/
    └── config.toml
```

## Instalasi
Memerlukan Python 3. Jalankan di folder proyek:

```
pip install -r requirements.txt
```

## Menjalankan Aplikasi
```
streamlit run app.py
```
Buka http://localhost:8501 jika browser tidak terbuka otomatis.

## Deploy ke Streamlit Community Cloud
GitHub Pages tidak bisa menjalankan Streamlit karena hanya melayani file statis. Kode disimpan di GitHub, lalu dijalankan lewat Streamlit Community Cloud.

### 1. Buat requirements.txt
Jalankan di Git Bash pada folder proyek:

```
pip freeze | grep -iE "^(streamlit|pandas|numpy|scikit-learn|scipy|joblib|matplotlib|seaborn)==" > requirements.txt
```

### 2. Upload ke GitHub
Buat repository kosong di GitHub, lalu jalankan:

```
git init
git add .
git commit -m "Aplikasi ML UAS"
git branch -M main
git remote add origin https://github.com/USERNAME/NAMA-REPO.git
git push -u origin main
```

File `app.py`, `requirements.txt`, file `.pkl`, dan folder `.streamlit` harus berada di root repository.

### 3. Deploy
1. Buka https://share.streamlit.io dan masuk dengan akun GitHub.
2. Klik **Create app**, lalu pilih bahwa aplikasi sudah ada.
3. Pilih repository, branch `main`, dan file `app.py`.
4. Buka **Advanced settings**, pilih **Python 3.14**.
5. Klik **Deploy**.

### 4. Memperbarui Aplikasi
Setelah mengubah kode, jalankan:

```
git add .
git commit -m "Pembaruan aplikasi"
git push
```

Aplikasi online akan diperbarui dari repository. Jika `requirements.txt` berubah, tunggu proses instalasi selesai.

## Menu
1. **Beranda:** ringkasan proyek dan anggota kelompok.
2. **Clustering:** pilihan jumlah cluster dan metode linkage, hasil cluster, Silhouette Score, visualisasi PCA, karakteristik cluster, dendrogram, dan penugasan pelanggan baru.
3. **Klasifikasi:** prediksi jenis kacang dari 16 fitur beserta probabilitasnya, dengan pilihan split 80:20, 70:30, atau 60:40.
4. **Riwayat:** riwayat clustering dan klasifikasi yang bisa diunduh.
5. **Evaluasi Model:**
   - **Klasifikasi:** accuracy, F1 macro, confusion matrix, classification report, feature importance, dan prediksi batch pada data uji.
   - **Clustering:** perbandingan Silhouette Score, jumlah anggota, dan visualisasi keempat metode linkage.

## Parameter Clustering
Metode utama adalah **ward dengan k=2** (Silhouette 0,258). Average dan single memiliki skor lebih tinggi pada k=2, tetapi hanya memisahkan 1-2 pelanggan dari sisanya, sehingga kurang berguna untuk segmentasi.

## Catatan
- Data berasal dari hasil notebook yang disimpan dalam file `.pkl`.
- Agglomerative tidak dapat memprediksi data baru secara langsung. Penugasan pelanggan baru memakai pusat cluster terdekat sebagai pendekatan.
- Agglomerative tidak menghasilkan noise.
- Silhouette Score ward yang rendah menunjukkan pemisahan cluster masih lemah.
- Riwayat hanya tersimpan selama sesi dan hilang saat halaman di-refresh.
- Versi scikit-learn harus sama dengan saat file `.pkl` dibuat.

## Sumber Dataset
- [Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers)
- [Dry Bean](https://archive.ics.uci.edu/dataset/602/dry+bean)

## Anggota Kelompok
| Nama | NIM | Peran |
|---|---|---|
| Chelsea Junior P | 2413020021 | Clustering |
| Wildanul Ikhsan | 2413020132 | Classification |
| Mohammad Mahfudin | 2413020130 | Aplikasi |