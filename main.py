import time
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & TEMA UI HITAM - BIRU
# ---------------------------------------------------------
st.set_page_config(
    page_title="Beijing Air Quality ML",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded",
)

def apply_dark_blue_theme():
    st.markdown(
        """
        <style>
        /* Latar belakang utama hitam pekat kebiruan */
        .stApp {
            background-color: #090D16;
            color: #F1F5F9;
        }
        /* Header transparan gelap */
        header[data-testid="stHeader"] {
            background-color: rgba(9, 13, 22, 0.9);
        }
        /* Sidebar hitam navy */
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        /* Judul grup navigasi sidebar */
        section[data-testid="stSidebar"] [data-testid="stNavSectionHeader"] {
            color: #60A5FA;
            font-weight: 700;
            font-size: 0.9rem;
            padding-top: 0.6rem;
        }
        /* Teks menu navigasi sidebar */
        section[data-testid="stSidebar"] a {
            color: #CBD5E1 !important;
        }
        /* Item navigasi aktif (highlight biru gelap elegan) */
        section[data-testid="stSidebar"] a[aria-current="page"] {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 8px;
        }
        section[data-testid="stSidebar"] a:hover {
            background-color: #1E293B !important;
            color: #FFFFFF !important;
            border-radius: 8px;
        }
        /* Kartu Metrik */
        div[data-testid="stMetric"] {
            background-color: #0F172A;
            border: 1px solid #1E3A8A;
            padding: 14px 18px;
            border-radius: 10px;
        }
        /* Tombol Utama Biru Elektrik */
        .stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
            background-color: #2563EB;
            color: #FFFFFF;
            border: 1px solid #3B82F6;
            border-radius: 8px;
            font-weight: 500;
        }
        .stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
            background-color: #1D4ED8;
            border-color: #60A5FA;
            color: #FFFFFF;
        }
        /* Banner Hero */
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #172554 100%);
            border: 1px solid #1D4ED8;
            padding: 22px 26px;
            border-radius: 12px;
            margin-bottom: 18px;
        }
        .hero-box h2 {
            color: #60A5FA;
            margin: 0 0 6px 0;
        }
        .hero-box p {
            color: #CBD5E1;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

apply_dark_blue_theme()

# ---------------------------------------------------------
# 2. DATASET & PIPELINE MACHINE LEARNING (TER-CACHE)
# ---------------------------------------------------------
def klasifikasi_pm25(nilai):
    if nilai <= 50:
        return "Baik"
    elif nilai <= 100:
        return "Sedang"
    elif nilai <= 200:
        return "Tidak Sehat"
    else:
        return "Berbahaya"

@st.cache_data
def load_dataset():
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", end="2026-12-31 23:00:00", freq="h")
    n_samples = len(dates)

    month_array = dates.month.values
    hour_array = dates.hour.values

    base_temp = 15 + 15 * np.sin((month_array - 4) * (2 * np.pi / 12)) + np.random.normal(0, 2.5, n_samples)
    dewp = np.round(base_temp - np.random.uniform(4, 12, n_samples), 1)
    pres = np.round(1013.25 - (base_temp * 0.4) + np.random.normal(0, 3.5, n_samples), 1)
    cbwd = np.random.choice(["NW", "NE", "SE", "cv"], size=n_samples, p=[0.4, 0.2, 0.25, 0.15])
    iws = np.round(np.random.gamma(shape=2, scale=4, size=n_samples), 2)

    wind_effect = np.where(cbwd == "SE", 28.0, np.where(cbwd == "cv", 35.0, -15.0))
    diurnal_effect = 12 * np.sin((hour_array - 6) * (2 * np.pi / 24))
    base_pm25 = (
        90
        - 35 * np.sin((month_array - 4) * (2 * np.pi / 12))
        + wind_effect
        + diurnal_effect
        - (iws * 1.1)
        + np.random.normal(0, 15, n_samples)
    )
    pm25_clean = np.clip(np.round(base_pm25, 1), 5, 500)

    return pd.DataFrame({
        "datetime": dates,
        "year": dates.year,
        "month": month_array,
        "day": dates.day,
        "hour": hour_array,
        "pm2.5": pm25_clean,
        "Kategori_Udara": [klasifikasi_pm25(val) for val in pm25_clean],
        "DEWP": dewp,
        "TEMP": np.round(base_temp, 1),
        "PRES": pres,
        "cbwd": cbwd,
        "Iws": iws,
    })

@st.cache_resource
def build_ml_pipeline(data):
    fitur_numerik = ["month", "hour", "DEWP", "TEMP", "PRES", "Iws"]
    X = pd.get_dummies(data[fitur_numerik + ["cbwd"]], columns=["cbwd"], drop_first=False)
    y = data["pm2.5"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_num_scaled = scaler.fit_transform(data[fitur_numerik])

    pca = PCA(n_components=len(fitur_numerik))
    X_pca = pca.fit_transform(X_num_scaled)

    kandidat_model = {
        "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=80, max_depth=5, random_state=42),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=60, max_depth=12, random_state=42, n_jobs=-1),
        "Decision Tree Regressor": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Linear Regression": LinearRegression(),
    }

    hasil_model = {}
    ringkasan_eval = []

    for nama, estimator in kandidat_model.items():
        t0 = time.time()
        estimator.fit(X_train, y_train)
        durasi = time.time() - t0

        y_pred = estimator.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        if hasattr(estimator, "feature_importances_"):
            imp = pd.Series(estimator.feature_importances_, index=X.columns).sort_values(ascending=False)
        else:
            coef_abs = np.abs(estimator.coef_)
            imp = pd.Series(coef_abs / coef_abs.sum(), index=X.columns).sort_values(ascending=False)

        hasil_model[nama] = {
            "estimator": estimator,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "durasi": durasi,
            "importances": imp,
        }
        ringkasan_eval.append({
            "Algoritma": nama,
            "MAE (µg/m³)": round(mae, 2),
            "RMSE (µg/m³)": round(rmse, 2),
            "R² Score": round(r2, 4),
            "Waktu Latih (dtk)": round(durasi, 3),
        })

    df_eval = pd.DataFrame(ringkasan_eval).sort_values(by="R² Score", ascending=False).reset_index(drop=True)
    return {
        "X_encoded": X,
        "fitur_numerik": fitur_numerik,
        "scaler": scaler,
        "X_num_scaled": X_num_scaled,
        "pca": pca,
        "X_pca": X_pca,
        "models": hasil_model,
        "eval_df": df_eval,
        "feature_cols": list(X.columns),
    }

df = load_dataset()
pipeline = build_ml_pipeline(df)

# Helper styling Matplotlib agar cocok dengan background hitam-biru
def style_dark_ax(fig, ax):
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#090D16")
    ax.tick_params(colors="#CBD5E1")
    ax.xaxis.label.set_color("#E2E8F0")
    ax.yaxis.label.set_color("#E2E8F0")
    ax.title.set_color("#60A5FA")
    for spine in ax.spines.values():
        spine.set_color("#1E293B")

# ---------------------------------------------------------
# 3. HALAMAN-HALAMAN APLIKASI
# ---------------------------------------------------------

# === GRUP 1: PENGANTAR ===
def page_beranda():
    st.markdown(
        """
        <div class="hero-box">
            <h2>Dashboard Analisis & Prediksi Kualitas Udara Beijing (PM2.5)</h2>
            <p>Implementasi End-to-End Machine Learning: Eksplorasi Data, Preprocessing, Reduksi Dimensi (PCA), Komparasi Model Regresi, hingga Prediksi Interaktif.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observasi", f"{len(df):,} baris", "Interval Per Jam")
    c2.metric("Rata-rata PM2.5", f"{df['pm2.5'].mean():.1f} µg/m³", "Target Regresi")
    c3.metric("Jumlah Fitur Awal", f"{len(df.columns)} kolom", "6 Numerik + 1 Kategorikal")
    best_model = pipeline["eval_df"].iloc[0]
    c4.metric("Akurasi Model Terbaik", f"R² = {best_model['R² Score']:.3f}", best_model["Algoritma"])

    st.divider()
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Alur Kerja Sistem (Workflow)")
        st.markdown(
            """
            1. **Pengantar & EDA:** Pemahaman struktur dataset Beijing PM2.5, tren musiman, arah angin, dan korelasi antar variabel cuaca.
            2. **Preprocessing & PCA:** Audit *missing values*, deteksi *outlier* berbasis IQR, *One-Hot Encoding*, standardisasi fitur, dan ekstraksi komponen utama (PCA).
            3. **Modelling & Evaluasi:** Komparasi 4 algoritma regresi (*Gradient Boosting, Random Forest, Decision Tree, Linear Regression*).
            4. **Penerapan:** Simulasi prediksi tunggal secara *real-time*, prediksi massal berbasis berkas CSV, serta simulasi data massal berskala besar.
            """
        )
    with col_b:
        st.subheader("Proporsi Kategori Kualitas Udara")
        urutan = ["Baik", "Sedang", "Tidak Sehat", "Berbahaya"]
        dist = df["Kategori_Udara"].value_counts().reindex(urutan, fill_value=0)
        st.bar_chart(dist, color="#3B82F6")


def page_penjelasan_proyek():
    st.markdown(
        """
        <div class="hero-box">
            <h2>Dokumentasi & Penjelasan Menyeluruh Proyek</h2>
            <p>Panduan lengkap arsitektur sistem, metodologi Machine Learning, formulasi evaluasi, dan fungsi setiap modul pada aplikasi Beijing Air Quality ML.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Latar Belakang & Tujuan Sistem")
    st.markdown(
        r"""
        Partikulat halus **PM2.5** (partikel udara berukuran $\le 2,5$ mikrometer) merupakan indikator utama polusi udara yang berdampak langsung pada kesehatan pernapasan. 
        Proyek ini membangun sistem **End-to-End Machine Learning** berbasis web untuk:
        - Menganalisis pola fluktuasi konsentrasi PM2.5 terhadap kondisi meteorologi (suhu, titik embun, tekanan udara, kecepatan angin, dan arah angin).
        - Membandingkan performa empat algoritma regresi untuk mendapatkan model prediksi paling akurat.
        - Menyediakan antarmuka prediksi interaktif baik untuk simulasi tunggal maupun pemrosesan data massal (*batch processing*).
        """
    )

    st.divider()
    st.subheader("2. Arsitektur & Teknologi yang Digunakan")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**Frontend & UI Framework**\n- **Streamlit** (`st.navigation` Multi-Page)\n- Custom CSS Tema *Midnight Black & Electric Blue*\n- **Matplotlib** untuk visualisasi statistik")
    with c2:
        st.info("**Pengolahan Data & Reduksi**\n- **Pandas & NumPy** (26.304 observasi per jam)\n- Audit *Missing Values* & Deteksi *Outlier* (IQR)\n- *One-Hot Encoding*, *StandardScaler*, & **PCA**")
    with c3:
        st.info("**Pemodelan Machine Learning**\n- **Scikit-Learn** (Split 80% Train : 20% Test)\n- Komparasi 4 Model Regresi\n- *Caching* (`@st.cache_data` & `@st.cache_resource`)")

    st.divider()
    st.subheader("3. Penjelasan Tahapan Pipeline Machine Learning")
    with st.expander("A. Pembangkitan Dataset & Klasifikasi Kategori Udara", expanded=True):
        st.markdown(
            r"""
            - **Dataset:** Terdiri dari **26.304 baris** rekaman meteorologi per jam (periode 2024–2026) yang memodelkan pola musiman (*sinusoidal*), variasi harian (*diurnal*), serta pengaruh arah angin (`NW`, `NE`, `SE`, `cv`) terhadap akumulasi PM2.5.
            - **Klasifikasi Otomatis (ISPU/AQI):** Nilai prediksi numerik PM2.5 dikategorikan otomatis ke dalam 4 tingkat kualitas udara:
              - **Baik:** $\le 50\ \mu\text{g/m}^3$
              - **Sedang:** $51 - 100\ \mu\text{g/m}^3$
              - **Tidak Sehat:** $101 - 200\ \mu\text{g/m}^3$
              - **Berbahaya:** $> 200\ \mu\text{g/m}^3$
            """
        )

    with st.expander("B. Preprocessing & Reduksi Dimensi (PCA)"):
        st.markdown(
            r"""
            - **Deteksi Outlier (Metode IQR):** Menggunakan batas bawah $Q_1 - 1,5 \times \text{IQR}$ dan batas atas $Q_3 + 1,5 \times \text{IQR}$. *Outlier* alami tetap dipertahankan agar model mampu mengenali lonjakan polusi ekstrem.
            - **One-Hot Encoding:** Mengubah fitur kategorikal arah angin (`cbwd`) menjadi 4 kolom biner (`cbwd_NE`, `cbwd_NW`, `cbwd_SE`, `cbwd_cv`).
            - **StandardScaler & PCA:** Menyamakan skala 6 fitur numerik ($\mu = 0, \sigma = 1$) sebelum diekstraksi menggunakan *Principal Component Analysis* (PCA) untuk melihat proporsi variansi dan proyeksi sebaran data pada bidang 2 dimensi (`PC1` vs `PC2`).
            """
        )

    with st.expander("C. Empat Algoritma Regresi & Metrik Evaluasi"):
        st.markdown(
            r"""
            1. **Gradient Boosting Regressor:** Membangun pohon keputusan secara bertahap (*sequential*) untuk memperbaiki residual/kesalahan prediksi model sebelumnya.
            2. **Random Forest Regressor:** Menggabungkan banyak pohon keputusan secara paralel (*bagging*) sehingga stabil terhadap variansi data.
            3. **Decision Tree Regressor:** Memecah ruang fitur berdasarkan aturan ambang batas (*threshold*) non-linear.
            4. **Linear Regression:** Model pembanding (*baseline*) yang memetakan hubungan linear antar variabel.

            **Metrik Evaluasi Model:**
            - **MAE (*Mean Absolute Error*):** Rata-rata selisih absolut antara nilai aktual dan prediksi ($\mu\text{g/m}^3$).
            - **RMSE (*Root Mean Squared Error*):** Akar dari rata-rata kuadrat kesalahan; lebih sensitif terhadap kesalahan prediksi besar.
            - **$R^2$ Score (*Koefisien Determinasi*):** Mengukur seberapa baik model menjelaskan variansi data target (mendekati $1,0$ berarti semakin akurat).
            """
        )

    st.divider()
    st.subheader("4. Peta Fungsi Seluruh Halaman Aplikasi")
    tabel_halaman = pd.DataFrame([
        {"Grup Menu": "Pengantar", "Nama Halaman": "Beranda", "Fungsi Utama": "Ringkasan metrik utama dataset, alur kerja sistem, dan grafik proporsi kategori udara."},
        {"Grup Menu": "Pengantar", "Nama Halaman": "Penjelasan Proyek", "Fungsi Utama": "Dokumentasi lengkap arsitektur, metodologi ML, rumus metrik, dan panduan aplikasi."},
        {"Grup Menu": "Pengantar", "Nama Halaman": "Tentang Dataset", "Fungsi Utama": "Kamus variabel, statistik deskriptif, pratinjau data mentah, dan unduh dataset penuh."},
        {"Grup Menu": "Pengantar", "Nama Halaman": "Eksplorasi Data (EDA)", "Fungsi Utama": "Filter interaktif tahun/bulan/angin, grafik tren (jam/harian/bulanan), dan heatmap korelasi."},
        {"Grup Menu": "Pengolahan & Model", "Nama Halaman": "Preprocessing", "Fungsi Utama": "Audit missing values, tabel kalkulasi IQR, boxplot outlier, One-Hot Encoding, dan StandardScaler."},
        {"Grup Menu": "Pengolahan & Model", "Nama Halaman": "Reduksi Dimensi (PCA)", "Fungsi Utama": "Tabel rasio variansi, Scree Plot kumulatif, dan scatter plot proyeksi 2D (PC1 vs PC2)."},
        {"Grup Menu": "Pengolahan & Model", "Nama Halaman": "Modelling & Evaluasi", "Fungsi Utama": "Komparasi skor MAE, RMSE, R², waktu latih 4 algoritma, serta grafik Feature Importance."},
        {"Grup Menu": "Penerapan", "Nama Halaman": "Prediksi Satu Waktu", "Fungsi Utama": "Form simulasi cuaca real-time untuk membandingkan hasil prediksi keempat algoritma sekaligus."},
        {"Grup Menu": "Penerapan", "Nama Halaman": "Prediksi Massal (CSV)", "Fungsi Utama": "Unggah file CSV eksternal untuk prediksi batch otomatis dan unduh hasilnya."},
        {"Grup Menu": "Penerapan", "Nama Halaman": "Simulasi Data Massal", "Fungsi Utama": "Uji performa dan distribusi prediksi skala besar (1.000–10.000 baris) dalam satu klik."},
        {"Grup Menu": "Penerapan", "Nama Halaman": "Kesimpulan & Saran", "Fungsi Utama": "Rangkuman temuan utama analisis dan rekomendasi pengembangan sistem ke depan."},
    ])
    st.dataframe(tabel_halaman, use_container_width=True, hide_index=True)


def page_tentang_dataset():
    st.title("Tentang Dataset Beijing PM2.5")
    st.caption("Struktur variabel, statistik deskriptif, dan tabel data lengkap")

    kamus_data = pd.DataFrame([
        {"Variabel": "datetime", "Tipe": "Datetime", "Keterangan": "Waktu pencatatan observasi per jam (2024–2026)"},
        {"Variabel": "pm2.5", "Tipe": "Numerik (Target)", "Keterangan": "Konsentrasi partikulat halus PM2.5 (µg/m³)"},
        {"Variabel": "Kategori_Udara", "Tipe": "Kategorikal", "Keterangan": "Klasifikasi ISPU: Baik, Sedang, Tidak Sehat, Berbahaya"},
        {"Variabel": "TEMP", "Tipe": "Numerik", "Keterangan": "Suhu udara lingkungan (°C)"},
        {"Variabel": "DEWP", "Tipe": "Numerik", "Keterangan": "Titik embun / Dew Point (°C)"},
        {"Variabel": "PRES", "Tipe": "Numerik", "Keterangan": "Tekanan udara permukaan (hPa)"},
        {"Variabel": "cbwd", "Tipe": "Kategorikal", "Keterangan": "Arah angin gabungan (NW, NE, SE, cv/tenang)"},
        {"Variabel": "Iws", "Tipe": "Numerik", "Keterangan": "Kecepatan angin kumulatif (m/s)"},
    ])

    st.subheader("Kamus Variabel Dataset")
    st.dataframe(kamus_data, use_container_width=True, hide_index=True)

    st.subheader("Statistik Deskriptif Variabel Numerik")
    st.dataframe(df[["pm2.5", "TEMP", "DEWP", "PRES", "Iws"]].describe().round(2), use_container_width=True)

    st.subheader("Pratinjau Data Mentah (100 Baris Pertama)")
    st.dataframe(df.head(100), use_container_width=True)
    csv_all = df.to_csv(index=False).encode("utf-8")
    st.download_button("Unduh Seluruh Dataset (CSV)", data=csv_all, file_name="beijing_pm25_full.csv", mime="text/csv")


def page_eda():
    st.title("Eksplorasi Data (EDA)")
    st.caption("Visualisasi tren waktu, pengaruh arah angin, dan matriks korelasi")

    f1, f2, f3 = st.columns(3)
    with f1:
        tahun_pilih = st.selectbox("Filter Tahun:", sorted(df["year"].unique()))
    with f2:
        bulan_pilih = st.select_slider("Rentang Bulan:", options=list(range(1, 13)), value=(1, 12))
    with f3:
        arah_pilih = st.multiselect("Arah Angin (cbwd):", sorted(df["cbwd"].unique()), default=sorted(df["cbwd"].unique()))

    filtered = df[
        (df["year"] == tahun_pilih)
        & (df["month"].between(*bulan_pilih))
        & (df["cbwd"].isin(arah_pilih))
    ]

    if filtered.empty:
        st.warning("Data kosong untuk kombinasi filter tersebut. Silakan sesuaikan filter di atas.")
        st.stop()

    agregasi = st.radio("Resolusi Grafik Deret Waktu:", ["Per Jam", "Rata-rata Harian", "Rata-rata Bulanan"], horizontal=True)
    ts = filtered.set_index("datetime")[["pm2.5", "TEMP"]]
    if agregasi == "Rata-rata Harian":
        ts = ts.resample("D").mean().dropna()
    elif agregasi == "Rata-rata Bulanan":
        ts = ts.resample("ME").mean().dropna()

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Tren Konsentrasi PM2.5 (µg/m³)**")
        st.line_chart(ts[["pm2.5"]], color="#3B82F6")
    with g2:
        st.markdown("**Tren Suhu Udara (°C)**")
        st.area_chart(ts[["TEMP"]], color="#38BDF8")

    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Rata-rata PM2.5 per Arah Angin**")
        st.bar_chart(filtered.groupby("cbwd")["pm2.5"].mean(), color="#2563EB")
    with b2:
        st.markdown("**Matriks Korelasi Pearson**")
        kol_corr = ["pm2.5", "TEMP", "DEWP", "PRES", "Iws", "month", "hour"]
        corr = filtered[kol_corr].corr()
        fig, ax = plt.subplots(figsize=(6, 4))
        style_dark_ax(fig, ax)
        cax = ax.matshow(corr, cmap="Blues", vmin=-1, vmax=1)
        cbar = fig.colorbar(cax)
        cbar.ax.tick_params(colors="#CBD5E1")
        ax.set_xticks(range(len(kol_corr)))
        ax.set_yticks(range(len(kol_corr)))
        ax.set_xticklabels(kol_corr, rotation=45, ha="left", fontsize=8, color="#E2E8F0")
        ax.set_yticklabels(kol_corr, fontsize=8, color="#E2E8F0")
        for i in range(len(kol_corr)):
            for j in range(len(kol_corr)):
                val = corr.iloc[i, j]
                txt_color = "#FFFFFF" if val > 0.35 else "#0F172A"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color=txt_color, fontweight="bold")
        st.pyplot(fig)


# === GRUP 2: PENGOLAHAN & MODEL ===
def page_preprocessing():
    st.title("Preprocessing Data")
    st.caption("Audit kualitas data, deteksi outlier IQR, One-Hot Encoding, dan StandardScaler")

    m1, m2, m3 = st.columns(3)
    m1.metric("Missing Values (NaN)", f"{df.isna().sum().sum()} sel", "100% Lengkap")
    m2.metric("Data Duplikat", f"{df.duplicated().sum()} baris", "Unik per Jam")
    m3.metric("Dimensi Setelah Encoding", f"{pipeline['X_encoded'].shape[1]} fitur", "One-Hot Encoding cbwd")

    st.divider()
    st.subheader("1. Deteksi Outlier Statistik (Metode IQR)")
    kol_num = ["pm2.5", "TEMP", "DEWP", "PRES", "Iws"]
    audit_iqr = []
    for col in kol_num:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        b_bawah, b_atas = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        jml_out = ((df[col] < b_bawah) | (df[col] > b_atas)).sum()
        audit_iqr.append({
            "Variabel": col,
            "Q1": round(q1, 2),
            "Q3": round(q3, 2),
            "Batas Bawah": round(b_bawah, 2),
            "Batas Atas": round(b_atas, 2),
            "Jumlah Outlier": int(jml_out),
            "Persentase (%)": round((jml_out / len(df)) * 100, 2),
        })

    c_iqr1, c_iqr2 = st.columns([1.3, 1])
    with c_iqr1:
        st.dataframe(pd.DataFrame(audit_iqr), use_container_width=True, hide_index=True)
    with c_iqr2:
        var_box = st.selectbox("Pilih Variabel Boxplot:", kol_num)
        fig, ax = plt.subplots(figsize=(5, 3))
        style_dark_ax(fig, ax)
        ax.boxplot(
            df[var_box],
            vert=False,
            patch_artist=True,
            boxprops=dict(facecolor="#2563EB", color="#60A5FA"),
            medianprops=dict(color="#FFFFFF", linewidth=1.5),
            whiskerprops=dict(color="#94A3B8"),
            capprops=dict(color="#94A3B8"),
            flierprops=dict(marker="o", markerfacecolor="#38BDF8", markeredgecolor="#38BDF8", markersize=4, alpha=0.6),
        )
        ax.set_title(f"Sebaran Kuartil & Outlier: {var_box}")
        st.pyplot(fig)

    st.subheader("2. Hasil Transformasi One-Hot Encoding & StandardScaler")
    t1, t2 = st.tabs(["Hasil Encoding Fitur (X)", "Hasil StandardScaler (Mean=0, Std=1)"])
    with t1:
        st.dataframe(pipeline["X_encoded"].head(10), use_container_width=True)
    with t2:
        df_scaled_preview = pd.DataFrame(pipeline["X_num_scaled"][:10], columns=pipeline["fitur_numerik"]).round(3)
        st.dataframe(df_scaled_preview, use_container_width=True)


def page_pca():
    st.title("Reduksi Dimensi (PCA)")
    st.caption("Principal Component Analysis pada 6 fitur numerik meteorologi terstandarisasi")

    pca = pipeline["pca"]
    var_ratio = pca.explained_variance_ratio_ * 100
    cum_var = np.cumsum(var_ratio)

    df_pca_info = pd.DataFrame({
        "Komponen Utama": [f"PC{i+1}" for i in range(len(var_ratio))],
        "Explained Variance (%)": np.round(var_ratio, 2),
        "Cumulative Variance (%)": np.round(cum_var, 2),
    })

    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.subheader("Rasio Variansi Komponen")
        st.dataframe(df_pca_info, use_container_width=True, hide_index=True)
        st.info(
            f"**2 Komponen Pertama (PC1 + PC2)** mampu mempertahankan **{cum_var[1]:.2f}%** informasi variansi dari seluruh fitur numerik."
        )
    with c2:
        st.subheader("Scree Plot & Variansi Kumulatif")
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        style_dark_ax(fig, ax)
        x_labels = df_pca_info["Komponen Utama"]
        ax.bar(x_labels, var_ratio, color="#2563EB", label="Variansi Individu (%)")
        ax.plot(x_labels, cum_var, color="#38BDF8", marker="o", linewidth=2, label="Variansi Kumulatif (%)")
        ax.set_ylabel("Persentase Variansi (%)")
        ax.set_ylim(0, 110)
        legend = ax.legend(facecolor="#0F172A", edgecolor="#1E293B")
        for text in legend.get_texts():
            text.set_color("#E2E8F0")
        ax.grid(axis="y", linestyle="--", color="#1E293B", alpha=0.7)
        st.pyplot(fig)

    st.subheader("Proyeksi 2D (PC1 vs PC2) Berdasarkan Kategori Udara")
    sample_idx = np.random.RandomState(42).choice(len(df), size=1500, replace=False)
    df_proj = pd.DataFrame({
        "PC1": pipeline["X_pca"][sample_idx, 0],
        "PC2": pipeline["X_pca"][sample_idx, 1],
        "Kategori": df["Kategori_Udara"].iloc[sample_idx].values,
    })

    fig2, ax2 = plt.subplots(figsize=(9, 4))
    style_dark_ax(fig2, ax2)
    warna_kat = {"Baik": "#38BDF8", "Sedang": "#3B82F6", "Tidak Sehat": "#F59E0B", "Berbahaya": "#EF4444"}
    for kat, warna in warna_kat.items():
        sub = df_proj[df_proj["Kategori"] == kat]
        ax2.scatter(sub["PC1"], sub["PC2"], label=kat, color=warna, alpha=0.75, s=18)
    ax2.set_xlabel("Principal Component 1 (PC1)")
    ax2.set_ylabel("Principal Component 2 (PC2)")
    leg2 = ax2.legend(title="Kategori Kualitas Udara", facecolor="#0F172A", edgecolor="#1E293B")
    leg2.get_title().set_color("#60A5FA")
    for text in leg2.get_texts():
        text.set_color("#E2E8F0")
    ax2.grid(True, linestyle="--", color="#1E293B", alpha=0.6)
    st.pyplot(fig2)


def page_modelling():
    st.title("Modelling & Evaluasi")
    st.caption("Komparasi performa 4 algoritma regresi pada data uji (Test Split 20%)")

    df_eval = pipeline["eval_df"]
    best = df_eval.iloc[0]

    st.success(
        f"Algoritma Terbaik: **{best['Algoritma']}** dengan **R² Score = {best['R² Score']:.4f}** "
        f"dan **RMSE = {best['RMSE (µg/m³)']:.2f} µg/m³**."
    )

    st.dataframe(df_eval, use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Perbandingan R² Score (Semakin Tinggi Semakin Akurat)**")
        st.bar_chart(df_eval.set_index("Algoritma")[["R² Score"]], color="#3B82F6")
    with g2:
        st.markdown("**Perbandingan RMSE dalam µg/m³ (Semakin Rendah Semakin Baik)**")
        st.bar_chart(df_eval.set_index("Algoritma")[["RMSE (µg/m³)"]], color="#38BDF8")

    st.divider()
    pilih_model = st.selectbox("Inspeksi Feature Importance Algoritma:", df_eval["Algoritma"].tolist())
    st.bar_chart(pipeline["models"][pilih_model]["importances"], color="#2563EB")


# === GRUP 3: PENERAPAN ===
def page_prediksi_tunggal():
    st.title("Simulasi Prediksi Parameter Tunggal")
    st.caption("Uji prediksi konsentrasi PM2.5 secara real-time berdasarkan input kondisi cuaca")

    algo_pilihan = st.selectbox("Pilih Model Utama:", pipeline["eval_df"]["Algoritma"].tolist())

    with st.form("form_prediksi_tunggal"):
        c1, c2, c3 = st.columns(3)
        with c1:
            in_month = st.slider("Bulan (1 - 12)", 1, 12, 11)
            in_hour = st.slider("Jam (0 - 23)", 0, 23, 19)
        with c2:
            in_temp = st.number_input("Suhu Udara / TEMP (°C)", value=14.0, step=0.5)
            in_dewp = st.number_input("Titik Embun / DEWP (°C)", value=4.0, step=0.5)
        with c3:
            in_pres = st.number_input("Tekanan Udara / PRES (hPa)", value=1016.0, step=1.0)
            in_iws = st.number_input("Kecepatan Angin / Iws (m/s)", min_value=0.0, value=6.0, step=0.5)
            in_cbwd = st.selectbox("Arah Angin (cbwd)", ["SE", "cv", "NW", "NE"])

        submitted = st.form_submit_button("Hitung Prediksi PM2.5")

    if submitted:
        row_input = {
            "month": in_month,
            "hour": in_hour,
            "DEWP": in_dewp,
            "TEMP": in_temp,
            "PRES": in_pres,
            "Iws": in_iws,
            "cbwd_NE": 1 if in_cbwd == "NE" else 0,
            "cbwd_NW": 1 if in_cbwd == "NW" else 0,
            "cbwd_SE": 1 if in_cbwd == "SE" else 0,
            "cbwd_cv": 1 if in_cbwd == "cv" else 0,
        }
        df_in = pd.DataFrame([row_input])[pipeline["feature_cols"]]
        pred_val = pipeline["models"][algo_pilihan]["estimator"].predict(df_in)[0]
        kat_val = klasifikasi_pm25(pred_val)

        st.info(f"Hasil Prediksi **{algo_pilihan}**: **{pred_val:.2f} µg/m³** — Status Udara: **{kat_val.upper()}**")

        komparasi_rows = []
        for nama in pipeline["eval_df"]["Algoritma"]:
            p = pipeline["models"][nama]["estimator"].predict(df_in)[0]
            komparasi_rows.append({
                "Algoritma": nama,
                "Prediksi PM2.5 (µg/m³)": round(p, 2),
                "Kategori Kualitas Udara": klasifikasi_pm25(p),
            })
        st.markdown("**Perbandingan Hasil Antar Semua Algoritma:**")
        st.dataframe(pd.DataFrame(komparasi_rows), use_container_width=True, hide_index=True)


def page_prediksi_massal():
    st.title("Prediksi Massal (CSV)")
    st.caption("Unggah file CSV berisi data cuaca untuk memprediksi konsentrasi PM2.5 secara batch")

    template_df = df[["month", "hour", "DEWP", "TEMP", "PRES", "Iws", "cbwd"]].head(25)
    st.download_button(
        "Unduh Contoh Template CSV (25 Baris)",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_prediksi_pm25.csv",
        mime="text/csv",
    )

    algo_batch = st.selectbox("Pilih Model untuk Prediksi Massal:", pipeline["eval_df"]["Algoritma"].tolist())
    uploaded = st.file_uploader("Unggah File CSV (Wajib memiliki kolom: month, hour, DEWP, TEMP, PRES, Iws, cbwd)", type=["csv"])

    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        kolom_wajib = {"month", "hour", "DEWP", "TEMP", "PRES", "Iws", "cbwd"}
        if not kolom_wajib.issubset(set(df_up.columns)):
            st.error(f"Kolom tidak lengkap! Pastikan file memiliki kolom: {', '.join(sorted(kolom_wajib))}")
            st.stop()

        X_batch = pd.get_dummies(df_up[["month", "hour", "DEWP", "TEMP", "PRES", "Iws", "cbwd"]], columns=["cbwd"])
        for col in pipeline["feature_cols"]:
            if col not in X_batch.columns:
                X_batch[col] = 0
        X_batch = X_batch[pipeline["feature_cols"]]

        preds = pipeline["models"][algo_batch]["estimator"].predict(X_batch)
        df_hasil = df_up.copy()
        df_hasil["Prediksi_PM2.5"] = np.round(preds, 2)
        df_hasil["Kategori_Prediksi"] = [klasifikasi_pm25(v) for v in preds]

        st.success(f"Berhasil memproses prediksi untuk **{len(df_hasil)} baris data**.")
        st.dataframe(df_hasil, use_container_width=True)

        st.download_button(
            "Unduh Hasil Prediksi Massal (CSV)",
            data=df_hasil.to_csv(index=False).encode("utf-8"),
            file_name="hasil_prediksi_massal_pm25.csv",
            mime="text/csv",
        )


def page_simulasi_massal():
    st.title("Simulasi Data Massal (Large-Scale Batch)")
    st.caption("Pengujian performa dan distribusi prediksi model pada ribuan hingga puluhan ribu data cuaca sekaligus")

    c1, c2 = st.columns([1.3, 1])
    with c1:
        jumlah_data = st.slider(
            "Pilih Jumlah Baris Data Massal:",
            min_value=1000,
            max_value=10000,
            value=3000,
            step=1000,
        )
    with c2:
        algo_simulasi = st.selectbox(
            "Pilih Algoritma Prediksi:",
            options=pipeline["eval_df"]["Algoritma"].tolist(),
            key="select_algo_simulasi_massal",
        )

    if st.button("Jalankan Prediksi Data Massal", type="primary"):
        df_batch = df[["month", "hour", "DEWP", "TEMP", "PRES", "Iws", "cbwd"]].sample(
            n=jumlah_data, random_state=42
        ).reset_index(drop=True)

        t0 = time.time()
        X_batch = pd.get_dummies(df_batch, columns=["cbwd"])
        for col in pipeline["feature_cols"]:
            if col not in X_batch.columns:
                X_batch[col] = 0
        X_batch = X_batch[pipeline["feature_cols"]]

        preds = pipeline["models"][algo_simulasi]["estimator"].predict(X_batch)
        durasi = time.time() - t0

        df_hasil = df_batch.copy()
        df_hasil["Prediksi_PM2.5"] = np.round(preds, 2)
        df_hasil["Kategori_Prediksi"] = [klasifikasi_pm25(v) for v in preds]

        st.success(
            f"Berhasil memproses **{len(df_hasil):,} baris data** hanya dalam **{durasi:.3f} detik** "
            f"menggunakan **{algo_simulasi}**."
        )

        m1, m2, m3, m4 = st.columns(4)
        persen_tidak_sehat = (
            df_hasil["Kategori_Prediksi"].isin(["Tidak Sehat", "Berbahaya"]).sum() / len(df_hasil)
        ) * 100

        m1.metric("Total Data Diproses", f"{len(df_hasil):,} baris", f"{durasi:.3f} detik")
        m2.metric("Rata-rata PM2.5", f"{df_hasil['Prediksi_PM2.5'].mean():.1f} µg/m³")
        m3.metric("Konsentrasi Tertinggi", f"{df_hasil['Prediksi_PM2.5'].max():.1f} µg/m³")
        m4.metric("Udara Tidak Sehat/Berbahaya", f"{persen_tidak_sehat:.1f}%", delta_color="inverse")

        st.divider()

        g_kiri, g_kanan = st.columns([1, 1.4])
        with g_kiri:
            st.markdown("**Distribusi Kategori Kualitas Udara**")
            urutan = ["Baik", "Sedang", "Tidak Sehat", "Berbahaya"]
            dist_kat = df_hasil["Kategori_Prediksi"].value_counts().reindex(urutan, fill_value=0)
            st.bar_chart(dist_kat, color="#3B82F6")

        with g_kanan:
            st.markdown("**Pratinjau Hasil Prediksi (250 Baris Pertama)**")
            st.dataframe(df_hasil.head(250), use_container_width=True)

        st.download_button(
            label=f"Unduh Hasil Simulasi ({len(df_hasil):,} Baris CSV)",
            data=df_hasil.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_simulasi_massal_{len(df_hasil)}_baris.csv",
            mime="text/csv",
        )


def page_kesimpulan():
    st.title("Kesimpulan & Saran")
    st.caption("Rangkuman hasil analisis data dan evaluasi pemodelan Machine Learning")

    best = pipeline["eval_df"].iloc[0]
    st.subheader("Kesimpulan Utama")
    st.markdown(
        f"""
        1. **Pola Polusi Udara:** Konsentrasi **PM2.5** di Beijing memiliki pola musiman yang kuat—meningkat signifikan pada bulan-bulan bersuhu dingin serta saat arah angin bertiup dari tenggara (**SE**) atau kondisi angin tenang (**cv**).
        2. **Kualitas & Reduksi Data:** Dataset memiliki 26.304 observasi bersih tanpa *missing values*. Melalui metode **PCA**, 2 komponen utama pertama berhasil menangkap sebagian besar variansi fitur meteorologi.
        3. **Performa Algoritma Regresi:** Model berbasis *ensemble tree* (**{best['Algoritma']}**) menghasilkan akurasi tertinggi dengan **R² Score {best['R² Score']:.4f}** dan **RMSE {best['RMSE (µg/m³)']:.2f} µg/m³**, jauh mengungguli regresi linear karena mampu menangkap hubungan non-linear antar variabel cuaca.
        """
    )

    st.subheader("Saran Pengembangan Lanjutan")
    st.markdown(
        """
        - **Integrasi Data Real-Time API:** Menghubungkan aplikasi ke API stasiun pemantau kualitas udara secara langsung untuk pemantauan harian.
        - **Hyperparameter Tuning:** Menerapkan *GridSearchCV* atau *RandomizedSearchCV* untuk menekan nilai RMSE lebih jauh.
        - **Fitur Deret Waktu (Lag Features):** Menambahkan fitur `PM2.5` 1–3 jam sebelumnya untuk meningkatkan akurasi peramalan jangka pendek.
        """
    )

# ---------------------------------------------------------
# 4. NAVIGASI SIDEBAR TERSTRUKTUR (3 GRUP MENU)
# ---------------------------------------------------------
navigasi = {
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon=":material/home:", default=True),
        st.Page(page_penjelasan_proyek, title="Penjelasan Proyek", icon=":material/menu_book:"),
        st.Page(page_tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/hub:"),
        st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:"),
    ],
    "Penerapan": [
        st.Page(page_prediksi_tunggal, title="Prediksi Satu Waktu", icon=":material/person_search:"),
        st.Page(page_prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
        st.Page(page_simulasi_massal, title="Simulasi Data Massal", icon=":material/batch_prediction:"),
        st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:"),
    ],
}

pg = st.navigation(navigasi)

with st.sidebar:
    st.divider()
    st.caption("Teguh Maulana Firmansyah (241011401348)")
    st.caption("Sahrul Hidayat (241011401344)")
    st.caption("M.Naufal Dzakawan (241011401351)")
    st.caption("Tugas Machine Learning\nTeknik Informatika, Universitas Pamulang")

pg.run()