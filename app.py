
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "air_quality_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Air Quality Classification",
    page_icon="🌿",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r") as f:
        metadata = json.load(f)

    return model, metadata


model, metadata = load_model()

# ==========================================
# HEADER
# ==========================================

st.title("🌿 Air Quality Classification")

st.markdown(
    """
    ### Sistem Klasifikasi Kualitas Udara

    Aplikasi Machine Learning untuk memperkirakan
    kategori kualitas udara berdasarkan parameter
    lingkungan yang dimasukkan pengguna.
    """
)

st.divider()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🌱 Air Quality")
st.sidebar.write("Navigation")

menu = st.sidebar.radio(
    "Pilih Menu",
    ["Dashboard", "Prediksi", "Tentang"]
)

st.sidebar.divider()

st.sidebar.caption(
    "Air Quality Classification | Machine Learning"
)

# ==========================================
# DASHBOARD
# ==========================================

if menu == "Dashboard":

    st.subheader("Dashboard")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Terbaik",
        metadata["model_name"]
    )

    col2.metric(
        "Jumlah Fitur",
        len(metadata["features"])
    )

    col3.metric(
        "Kategori",
        len(metadata["classes"])
    )

    st.divider()

    st.subheader("Tentang Sistem")

    st.write(
        """
        Sistem ini menggunakan algoritma Machine Learning
        untuk mengklasifikasikan kualitas udara berdasarkan
        data suhu, kelembapan, konsentrasi polutan,
        jarak kawasan industri, dan kepadatan penduduk.
        """
    )

    st.info(
        "Silakan pilih menu Prediksi untuk melakukan "
        "klasifikasi kualitas udara."
    )

# ==========================================
# PREDICTION
# ==========================================

elif menu == "Prediksi":

    st.subheader("Prediksi Kualitas Udara")

    st.write(
        "Masukkan nilai parameter lingkungan berikut."
    )

    with st.form("prediction_form"):

        values = {}

        col1, col2 = st.columns(2)

        for index, feature in enumerate(
            metadata["features"]
        ):

            info = metadata["feature_info"][feature]

            min_value = float(info["min"])
            max_value = float(info["max"])
            default_value = float(info["default"])

            container = col1 if index % 2 == 0 else col2

            with container:
                values[feature] = st.number_input(
                    feature.replace("_", " "),
                    min_value=min_value,
                    max_value=max_value,
                    value=default_value,
                    format="%.3f"
                )

        submitted = st.form_submit_button(
            "Analisis Kualitas Udara",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame(
            [values],
            columns=metadata["features"]
        )

        prediction = model.predict(input_data)[0]

        st.divider()

        st.subheader("Hasil Klasifikasi")

        st.success(
            f"Kategori kualitas udara: {prediction}"
        )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                input_data
            )[0]

            probability_df = pd.DataFrame({
                "Kategori": metadata["classes"],
                "Probabilitas": probabilities
            })

            probability_df["Persentase"] = (
                probability_df["Probabilitas"] * 100
            ).round(2)

            st.subheader("Probabilitas Setiap Kategori")

            st.bar_chart(
                probability_df.set_index("Kategori")[
                    "Persentase"
                ]
            )

            st.dataframe(
                probability_df[
                    ["Kategori", "Persentase"]
                ],
                use_container_width=True,
                hide_index=True
            )

        st.caption(
            "Hasil merupakan prediksi model Machine Learning, "
            "bukan pengukuran langsung atau penilaian resmi "
            "kualitas udara."
        )

# ==========================================
# ABOUT
# ==========================================

elif menu == "Tentang":

    st.subheader("Tentang Aplikasi")

    st.write(
        """
        Air Quality Classification merupakan proyek
        Data Mining yang menggunakan pendekatan
        klasifikasi Machine Learning.

        Proses pengembangan mengikuti tahapan
        Knowledge Discovery in Databases (KDD).
        """
    )

    st.write("**Model yang digunakan:**")
    st.write(metadata["model_name"])

    st.write("**Variabel input:**")
    st.write(metadata["features"])

    st.write("**Kategori target:**")
    st.write(metadata["classes"])

    st.info(
        "Aplikasi ini dikembangkan untuk keperluan "
        "pembelajaran dan penelitian akademik."
    )
