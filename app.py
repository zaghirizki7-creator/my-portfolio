from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zaghi | Data Portfolio", page_icon="📊", layout="wide")
BASE = Path(__file__).parent


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "data" / "train.csv")


@st.cache_resource
def load_bundle():
    return joblib.load(BASE / "model" / "models.joblib")


def show_image(filename):
    path = BASE / "assets" / filename
    if path.exists():
        st.image(str(path), width="stretch")


df = load_data()
bundle = load_bundle()
FEATURES = bundle["features"]

tab_home, tab_ml, tab_eda, tab_perf = st.tabs(
    ["🏠 Home", "🤖 ML Predictor", "📊 EDA Dashboard", "📈 Model Performance"])

# ============================ HOME ============================
with tab_home:
    st.title("My Portfolio with Streamlit")
    st.write("Portofolio ini berisi profil saya, project data, demo prediksi "
             "harga rumah, serta visualisasi data dan performa model.")
    st.divider()

    col_photo, col_bio = st.columns([1, 3])
    with col_photo:
        show_image("foto.png")
    with col_bio:
        st.header("Julianzaghi Rizki Ramadhan (Zaghi)")
        st.subheader("Junior Data Analyst · DSML Batch 43")
        st.markdown(
            "Lulusan Administrasi Bisnis (Bisnis Digital) Universitas Katolik "
            "Parahyangan yang sedang mendalami data science di Dibimbing.id. "
            "Saya menghubungkan kebutuhan bisnis dan marketing dengan analisis data.")
        st.markdown("**Keahlian:** Python · SQL · EDA · Data Visualization · "
                    "Machine Learning · Marketing")
        st.markdown("[LinkedIn]([https://www.linkedin.com/in/julianzaghi-rizki-4439a32a2/]) · [GitHub]([https://github.com/zaghirizki7-creator]) · [Email](mailto:[zaghirizki7@gmail.com])")

    col1, col2, col3 = st.columns(3)
    col1.metric("Project unggulan", "3")
    col2.metric("Sertifikasi Data Analyst", "2")
    col3.metric("Internship KOL Specialist", "2")

    st.divider()
    st.header("Proyek Saya")
    projects = [
        {"title": "Bike Sharing Model Monitoring", "image": "monitoring.png",
         "problem": "Model prediksi penyewaan sepeda bisa menurun akurasinya saat pola data berubah.",
         "approach": "Monitoring data drift dengan Evidently AI, alert otomatis 3 aturan, dan eksperimen retraining pada data 2012.",
         "impact": "MAE naik 57%–196% dari baseline 37,43. Drift fitur tidak menjelaskan penurunannya (korelasi ≈ −0,03), indikasi concept drift. Retraining menurunkan MAE rata-rata ±7%.",
         "link": "[https://colab.research.google.com/drive/16L__1xhnUp8AEzx4W-Gj_rQJ3kUuoow0?usp=sharing]"},
        {"title": "Hybrid Book Recommender", "image": "recsys.png",
         "problem": "Pembaca sulit menemukan buku yang cocok dari ribuan pilihan.",
         "approach": "Gabungan content-based (TF-IDF) dan item-based collaborative filtering, alpha dituning di data validasi (terbaik 0,2).",
         "impact": "Hybrid mengungguli baseline popularitas, Precision@10 sekitar 0,33.",
         "link": "[https://colab.research.google.com/drive/1TlLq6RST3qw0wM4QJzL9haqOpEtVQDc8?usp=sharing]"},
        {"title": "Vehicle Detection YOLOv8", "image": "yolo.png",
         "problem": "Menghitung kendaraan dari CCTV secara manual memakan waktu.",
         "approach": "Fine-tuning YOLOv8s pada dataset kendaraan CCTV (bus, car, motorbike, truck).",
         "impact": "mAP@0.5 0,943 dan mAP@0.5:0.95 0,766 pada test set.",
         "link": "[https://colab.research.google.com/drive/1vCu8FISmDjVGnRisuze6OhsSvedeStpK?usp=sharing]"},
    ]
    for col, p in zip(st.columns(3), projects):
        with col:
            with st.container(border=True):
                st.subheader(p["title"])
                show_image(p["image"])
                st.markdown(f"**Problem:** {p['problem']}")
                st.markdown(f"**Approach:** {p['approach']}")
                st.markdown(f"**Impact:** {p['impact']}")
                st.markdown(f"[Lihat project]({p['link']})")

# ======================== ML PREDICTOR ========================
with tab_ml:
    st.title("🏠 Prediksi Harga Rumah")
    st.write("Upload CSV dengan kolom berikut, lalu klik tombol prediksi.")
    st.code(", ".join(FEATURES))
    st.caption("Data penjualan rumah di Ames (Iowa, AS). Harga dalam USD, luas dalam sqft.")

    model_name = st.selectbox("Model", list(bundle["models"]), index=2, key="pred_model")
    file = st.file_uploader("Upload CSV", type="csv")
    use_sample = st.checkbox("Pakai data contoh (10 baris)")

    if st.button("🔮 Prediksi Harga"):
        data = None
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception:
                st.error("File tidak bisa dibaca. Pastikan formatnya CSV.")
        elif use_sample:
            data = df.head(10)
        else:
            st.warning("Upload CSV atau centang data contoh dulu.")

        if data is not None:
            missing = [c for c in FEATURES if c not in data.columns]
            if missing:
                st.error(f"Kolom tidak ditemukan: {', '.join(missing)}")
            elif data.empty:
                st.error("File tidak berisi data.")
            else:
                X = data[FEATURES].apply(pd.to_numeric, errors="coerce")
                if X.isna().all().all():
                    st.error("Semua nilai kosong atau bukan angka.")
                elif (X < 0).any().any():
                    st.error("Nilai tidak boleh negatif.")
                else:
                    n_empty = int(X.isna().sum().sum())
                    if n_empty:
                        st.warning(f"{n_empty} nilai kosong/bukan angka diisi median.")
                    price = bundle["models"][model_name].predict(X)
                    result = X.copy()
                    result.insert(0, "PredictedPrice", price.round(0))
                    col1, col2 = st.columns(2)
                    col1.metric("Jumlah rumah", len(result))
                    col2.metric("Rata-rata prediksi", f"${price.mean():,.0f}")
                    st.dataframe(result, width="stretch")

# ======================== EDA DASHBOARD =======================
with tab_eda:
    st.title("📊 EDA House Prices")

    areas = sorted(df["Neighborhood"].unique())
    selected = st.multiselect("Neighborhood", areas, default=areas)
    year_min, year_max = int(df["YearBuilt"].min()), int(df["YearBuilt"].max())
    low, high = st.slider("Tahun dibangun", year_min, year_max, (year_min, year_max))
    feature = st.selectbox("Fitur", FEATURES, index=1)

    df_f = df[df["Neighborhood"].isin(selected) & df["YearBuilt"].between(low, high)]

    if df_f.empty:
        st.warning("Tidak ada data untuk filter ini.")
    else:
        st.metric("Jumlah data", len(df_f))
        col_a, col_b = st.columns(2)
        with col_a:
            st.plotly_chart(px.histogram(df_f, x="SalePrice", title="Distribusi SalePrice"))
        with col_b:
            st.plotly_chart(px.histogram(df_f, x=feature, title=f"Distribusi {feature}"))

        quality = df_f.groupby("OverallQual")["SalePrice"].mean().reset_index()
        st.plotly_chart(px.bar(quality, x="OverallQual", y="SalePrice",
                               title="Rata-rata harga per kualitas rumah"))
        st.plotly_chart(px.scatter(df_f, x=feature, y="SalePrice", trendline="ols",
                                   title=f"{feature} vs SalePrice"))
        corr = df_f[FEATURES + ["SalePrice"]].corr()
        st.plotly_chart(px.imshow(corr, text_auto=".2f", title="Korelasi antar fitur",
                                  color_continuous_scale="RdBu_r", zmin=-1, zmax=1))
        if st.checkbox("Show raw data"):
            st.dataframe(df_f, width="stretch")

# ====================== MODEL PERFORMANCE =====================
with tab_perf:
    st.title("📈 Performa Model")
    name = st.selectbox("Pilih model", list(bundle["models"]), key="perf_model")
    m = bundle["metrics"][name]

    col1, col2, col3 = st.columns(3)
    col1.metric("RMSE", f"${m['RMSE']:,.0f}")
    col2.metric("MAE", f"${m['MAE']:,.0f}")
    col3.metric("R²", f"{m['R2']:.3f}")

    y_test = bundle["y_test"]
    fig = px.scatter(x=y_test, y=bundle["preds"][name], title="Aktual vs Prediksi",
                     labels={"x": "Harga aktual", "y": "Harga prediksi"})
    fig.add_shape(type="line", x0=y_test.min(), y0=y_test.min(),
                  x1=y_test.max(), y1=y_test.max(), line={"dash": "dash"})
    st.plotly_chart(fig)

    st.plotly_chart(px.line(bundle["curves"][name], x="train_size",
                            y=["train_rmse", "validation_rmse"], markers=True,
                            title="Learning Curve (RMSE)"))

    st.subheader("Perbandingan model")
    st.table(pd.DataFrame(bundle["metrics"]).T)
    st.caption("Batasan: hanya 8 fitur, data Ames, tidak berlaku untuk harga rumah di Indonesia.")
