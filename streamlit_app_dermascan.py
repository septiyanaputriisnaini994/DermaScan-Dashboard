import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="DermaScan Data Science Dashboard",
    page_icon="🩺",
    layout="wide",
)

DEFAULT_DATA_DIRS = [
    "dermascan_ready_dataset",
    "/kaggle/working/dermascan_ready_dataset",
    "./data",
]

LESION_FULL_NAME = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BCC": "Basal Cell Carcinoma",
    "AKIEC": "Actinic Keratoses / Intraepithelial Carcinoma",
    "BKL": "Benign Keratosis-like Lesion",
    "DF": "Dermatofibroma",
    "VASC": "Vascular Lesion",
}

HIGH_RISK_LABELS = ["AKIEC", "BCC", "MEL"]
LOW_RISK_LABELS = ["BKL", "DF", "NV", "VASC"]


@st.cache_data(show_spinner=False)
def read_csv_if_exists(path: str) -> pd.DataFrame | None:
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return None


@st.cache_data(show_spinner=False)
def read_json_if_exists(path: str) -> dict:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    return {}


def first_existing_data_dir() -> str:
    for candidate in DEFAULT_DATA_DIRS:
        if Path(candidate).exists():
            return candidate
    return DEFAULT_DATA_DIRS[0]


def load_data(data_dir: str, uploaded_combined, uploaded_train, uploaded_balanced, uploaded_val, uploaded_test):
    data_dir = Path(data_dir)

    combined = pd.read_csv(uploaded_combined) if uploaded_combined else read_csv_if_exists(str(data_dir / "combined_clean.csv"))
    train = pd.read_csv(uploaded_train) if uploaded_train else read_csv_if_exists(str(data_dir / "train_original.csv"))
    train_balanced = pd.read_csv(uploaded_balanced) if uploaded_balanced else read_csv_if_exists(str(data_dir / "train_balanced.csv"))
    val = pd.read_csv(uploaded_val) if uploaded_val else read_csv_if_exists(str(data_dir / "validation.csv"))
    test = pd.read_csv(uploaded_test) if uploaded_test else read_csv_if_exists(str(data_dir / "test.csv"))

    metrics = read_json_if_exists(str(data_dir / "evaluation_metrics.json"))
    data_dictionary = read_csv_if_exists(str(data_dir / "data_dictionary.csv"))

    return combined, train, train_balanced, val, test, metrics, data_dictionary


def safe_percentage(numerator: float, denominator: float) -> float:
    if denominator == 0 or pd.isna(denominator):
        return 0.0
    return float(numerator / denominator * 100)


def add_risk_label_if_missing(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return None
    df = df.copy()
    if "risk_label" not in df.columns and "label" in df.columns:
        df["risk_label"] = np.where(df["label"].isin(HIGH_RISK_LABELS), "High Risk", "Low Risk")
    return df


def metric_card(label: str, value, help_text: str | None = None):
    st.metric(label, value, help=help_text)


def distribution_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    table = (
        df[col]
        .value_counts(dropna=False)
        .rename_axis(col)
        .reset_index(name="jumlah")
    )
    table["persentase"] = (table["jumlah"] / table["jumlah"].sum() * 100).round(2)
    return table


def plot_class_distribution(df: pd.DataFrame, title: str):
    class_counts = distribution_table(df, "label")
    fig = px.bar(
        class_counts,
        x="label",
        y="jumlah",
        text="jumlah",
        hover_data=["persentase"],
        title=title,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_title="Kelas Lesi", yaxis_title="Jumlah Sampel")
    st.plotly_chart(fig, use_container_width=True)


def plot_risk_distribution(df: pd.DataFrame, title: str):
    risk_counts = distribution_table(df, "risk_label")
    fig = px.pie(
        risk_counts,
        names="risk_label",
        values="jumlah",
        title=title,
        hole=0.35,
    )
    st.plotly_chart(fig, use_container_width=True)


def compute_quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    one_hot_cols = [c for c in ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"] if c in df.columns]
    label_sum_invalid = np.nan
    if one_hot_cols:
        label_sum = df[one_hot_cols].sum(axis=1)
        label_sum_invalid = int((label_sum != 1).sum())

    duplicate_images = int(df.duplicated(subset=["image"]).sum()) if "image" in df.columns else np.nan
    missing_values = int(df.isna().sum().sum())
    missing_image_path = int(df["image_path"].isna().sum()) if "image_path" in df.columns else np.nan

    return pd.DataFrame(
        {
            "Aspek": [
                "Total baris",
                "Total kolom",
                "Total missing value",
                "Duplikasi image ID",
                "Missing image_path",
                "Baris dengan one-hot label tidak valid",
            ],
            "Nilai": [
                len(df),
                df.shape[1],
                missing_values,
                duplicate_images,
                missing_image_path,
                label_sum_invalid,
            ],
            "Interpretasi": [
                "Jumlah data setelah cleaning.",
                "Jumlah atribut yang tersedia setelah preprocessing.",
                "Semakin kecil semakin baik; missing harus ditangani sebelum analisis/model.",
                "Duplikasi perlu dihapus agar tidak terjadi kebocoran antar subset.",
                "Image path wajib tersedia karena model memakai citra sebagai input.",
                "Setiap baris idealnya hanya memiliki satu label lesi utama.",
            ],
        }
    )


def show_business_question_answer(df: pd.DataFrame):
    label_dist = distribution_table(df, "label")
    risk_dist = distribution_table(df, "risk_label")
    majority_class = label_dist.iloc[0]
    minority_class = label_dist.iloc[-1]
    imbalance_ratio = majority_class["jumlah"] / max(minority_class["jumlah"], 1)

    high_risk_count = int(df["risk_label"].eq("High Risk").sum())
    low_risk_count = int(df["risk_label"].eq("Low Risk").sum())
    high_risk_pct = safe_percentage(high_risk_count, len(df))

    st.subheader("Jawaban Pertanyaan Bisnis")

    st.markdown(
        f"""
        **1. Bagaimana komposisi kelas lesi kulit setelah data digabungkan dan dibersihkan?**  
        Kelas terbanyak adalah **{majority_class['label']}** sebanyak **{majority_class['jumlah']}** sampel,
        sedangkan kelas tersedikit adalah **{minority_class['label']}** sebanyak **{minority_class['jumlah']}** sampel.
        Rasio ketidakseimbangannya sekitar **{imbalance_ratio:.2f}:1**, sehingga teknik penanganan imbalance
        seperti oversampling/undersampling pada train set memang diperlukan.

        **2. Seberapa besar proporsi kasus High Risk dibandingkan Low Risk?**  
        Data bersih berisi **{high_risk_count}** sampel High Risk dan **{low_risk_count}** sampel Low Risk.
        Proporsi High Risk adalah **{high_risk_pct:.2f}%** dari seluruh data bersih. Insight ini penting karena
        tujuan utama proyek adalah membantu prioritisasi deteksi lesi berisiko tinggi.

        **3. Apakah data siap dipakai untuk pemodelan tanpa data leakage?**  
        Data dinilai siap apabila split train/validation/test dilakukan setelah cleaning dan deduplikasi,
        balancing hanya diterapkan pada train set, dan kolom target seperti `label`, `risk_label`, `label_idx`,
        serta `risk_idx` tidak dimasukkan sebagai fitur training. Pada proyek ini, input model adalah citra,
        sedangkan label hanya dipakai sebagai target evaluasi.
        """
    )


def show_split_comparison(train, train_balanced, val, test):
    available = []
    for name, frame in [
        ("Train Original", train),
        ("Train Balanced", train_balanced),
        ("Validation", val),
        ("Test", test),
    ]:
        if frame is not None and "label" in frame.columns:
            temp = frame.copy()
            temp["split"] = name
            available.append(temp)

    if not available:
        st.info("File split belum ditemukan. Jalankan notebook sampai bagian penyimpanan CSV, lalu muat ulang dashboard.")
        return

    split_df = pd.concat(available, ignore_index=True)
    fig = px.histogram(
        split_df,
        x="label",
        color="split",
        barmode="group",
        title="Perbandingan Distribusi Kelas per Split",
    )
    fig.update_layout(xaxis_title="Kelas Lesi", yaxis_title="Jumlah Sampel")
    st.plotly_chart(fig, use_container_width=True)

    split_summary = (
        split_df.groupby("split")
        .agg(jumlah=("label", "size"), jumlah_kelas=("label", "nunique"))
        .reset_index()
    )
    st.dataframe(split_summary, use_container_width=True)


def show_metrics(metrics: dict):
    if not metrics:
        st.info("File evaluation_metrics.json belum tersedia. Jalankan notebook sampai tahap evaluasi dan simpan artefak.")
        return

    risk = metrics.get("risk", {})
    lesion = metrics.get("lesion", {})
    training = metrics.get("training", {})
    inference = metrics.get("inference", {})

    st.subheader("Metrik Model")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk Accuracy", risk.get("accuracy", "-"))
    c2.metric("Risk Balanced Accuracy", risk.get("balanced_accuracy", "-"))
    c3.metric("High-Risk Recall", risk.get("high_risk_recall", "-"))
    c4.metric("ROC-AUC", risk.get("roc_auc", "-"))

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Lesion Accuracy", lesion.get("accuracy", "-"))
    c6.metric("Lesion Balanced Acc.", lesion.get("balanced_accuracy", "-"))
    c7.metric("Lesion Macro F1", lesion.get("macro_f1", "-"))
    c8.metric("Decision Threshold", risk.get("decision_threshold", "-"))

    st.markdown(
        f"""
        **Konfigurasi training/inference:** total epoch terlatih **{training.get('total_epochs_trained', '-')}**,
        snapshot ensemble **{training.get('num_snapshots', inference.get('ensemble_size', '-'))}**,
        TTA views **{inference.get('tta_views', '-')}**, dan color constancy **{inference.get('color_constancy', '-')}**.
        """
    )


def default_data_dictionary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["image", "string", "ID unik gambar lesi kulit.", "Identifier, bukan fitur numerik."],
            ["source_file", "string", "Nama file metadata asal.", "Dipakai untuk audit sumber data."],
            ["source_year", "integer/string", "Tahun sumber dataset, misalnya 2018 atau 2019.", "Dipakai untuk analisis sumber data."],
            ["label", "category", "Kelas lesi utama.", "Target output tambahan/multiclass."],
            ["risk_label", "category", "Kategori risiko: High Risk atau Low Risk.", "Target output utama/binary."],
            ["image_path", "string", "Lokasi file gambar pada runtime.", "Input pointer untuk membaca citra."],
            ["label_idx", "integer", "Encoding numerik dari label lesi.", "Target multiclass, jangan dijadikan fitur."],
            ["risk_idx", "integer", "Encoding numerik dari kategori risiko.", "Target binary, jangan dijadikan fitur."],
            ["MEL/NV/BCC/AKIEC/BKL/DF/VASC", "integer", "One-hot label dari metadata ISIC.", "Dipakai saat cleaning; tidak masuk fitur training."],
        ],
        columns=["Kolom", "Tipe Data", "Deskripsi", "Catatan Pemodelan"],
    )


def main():
    st.title("🩺 DermaScan Data Science Dashboard")
    st.caption("Dashboard EDA, explanatory analysis, data quality, dan ringkasan kesiapan modeling untuk dataset ISIC 2018–2019.")

    with st.sidebar:
        st.header("Sumber Data")
        data_dir = st.text_input(
            "Folder artefak notebook",
            value=first_existing_data_dir(),
            help="Isi dengan folder yang berisi combined_clean.csv, train_original.csv, train_balanced.csv, validation.csv, test.csv, dan evaluation_metrics.json.",
        )

        st.markdown("**Atau unggah file CSV manual:**")
        uploaded_combined = st.file_uploader("combined_clean.csv", type=["csv"])
        uploaded_train = st.file_uploader("train_original.csv", type=["csv"])
        uploaded_balanced = st.file_uploader("train_balanced.csv", type=["csv"])
        uploaded_val = st.file_uploader("validation.csv", type=["csv"])
        uploaded_test = st.file_uploader("test.csv", type=["csv"])

    combined, train, train_balanced, val, test, metrics, data_dictionary = load_data(
        data_dir,
        uploaded_combined,
        uploaded_train,
        uploaded_balanced,
        uploaded_val,
        uploaded_test,
    )

    combined = add_risk_label_if_missing(combined)
    train = add_risk_label_if_missing(train)
    train_balanced = add_risk_label_if_missing(train_balanced)
    val = add_risk_label_if_missing(val)
    test = add_risk_label_if_missing(test)

    if combined is None:
        st.warning(
            "Data utama belum ditemukan. Jalankan notebook sampai cell penyimpanan `combined_clean.csv`, "
            "atau unggah file `combined_clean.csv` lewat sidebar."
        )
        st.stop()

    required_cols = {"label", "risk_label"}
    missing_required = required_cols - set(combined.columns)
    if missing_required:
        st.error(f"Kolom wajib belum ada di combined_clean.csv: {', '.join(sorted(missing_required))}")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sampel Bersih", f"{len(combined):,}")
    c2.metric("Jumlah Kelas Lesi", combined["label"].nunique())
    c3.metric("High Risk", f"{combined['risk_label'].eq('High Risk').sum():,}")
    c4.metric("Low Risk", f"{combined['risk_label'].eq('Low Risk').sum():,}")

    tab_overview, tab_quality, tab_eda, tab_explain, tab_model, tab_dictionary = st.tabs(
        [
            "Ringkasan Proyek",
            "Data Wrangling & Quality",
            "EDA",
            "Explanatory Analysis",
            "Model Readiness",
            "Data Dictionary",
        ]
    )

    with tab_overview:
        st.subheader("Permasalahan dan Solusi Utama")
        st.markdown(
            """
            Banyak citra lesi kulit memiliki pola visual yang mirip, sementara identifikasi awal lesi berisiko tinggi
            membutuhkan prioritas yang cepat dan konsisten. Solusi utama proyek ini adalah membangun pipeline
            data science untuk menggabungkan metadata ISIC 2018–2019, membersihkan data, menganalisis distribusi
            kelas, lalu menyiapkan dataset dan model untuk klasifikasi risiko **High Risk vs Low Risk**.

            **Pertanyaan bisnis terukur:**
            1. Bagaimana distribusi kelas lesi kulit setelah proses penggabungan dan cleaning data?
            2. Berapa proporsi lesi High Risk dibandingkan Low Risk?
            3. Apakah data training sudah cukup siap untuk pemodelan tanpa data leakage?
            4. Seberapa baik model membedakan lesi High Risk dan Low Risk berdasarkan metrik evaluasi?
            """
        )

        st.subheader("Definisi Label Risiko")
        risk_map = pd.DataFrame(
            {
                "Risk Label": ["High Risk", "Low Risk"],
                "Kelas Lesi": [", ".join(HIGH_RISK_LABELS), ", ".join(LOW_RISK_LABELS)],
                "Tujuan Analisis": [
                    "Diprioritaskan karena berkaitan dengan lesi yang membutuhkan perhatian medis lebih serius.",
                    "Tetap dianalisis, tetapi bukan prioritas utama output risiko.",
                ],
            }
        )
        st.dataframe(risk_map, use_container_width=True)

    with tab_quality:
        st.subheader("Assessing & Cleaning Data")
        st.markdown(
            """
            Tahap quality check digunakan untuk memastikan data tidak langsung dipakai begitu saja. Dataset melewati
            proses standardisasi nama kolom, penggabungan label AK ke AKIEC, penghapusan label `UNK`, pemilihan baris
            dengan tepat satu label utama, pencocokan `image_path`, deduplikasi `image`, dan pemisahan data setelah
            cleaning untuk mencegah data leakage.
            """
        )
        st.dataframe(compute_quality_summary(combined), use_container_width=True)

        with st.expander("Missing value per kolom"):
            missing = (
                combined.isna()
                .sum()
                .rename_axis("kolom")
                .reset_index(name="missing_count")
                .sort_values("missing_count", ascending=False)
            )
            st.dataframe(missing, use_container_width=True)

        if "source_year" in combined.columns:
            st.subheader("Distribusi Sumber Data")
            source_year = distribution_table(combined, "source_year")
            fig = px.bar(source_year, x="source_year", y="jumlah", text="jumlah", title="Jumlah Sampel per Tahun Sumber")
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

    with tab_eda:
        st.subheader("Exploratory Data Analysis")
        col_a, col_b = st.columns(2)
        with col_a:
            plot_class_distribution(combined, "Distribusi Kelas Lesi pada Data Bersih")
        with col_b:
            plot_risk_distribution(combined, "Distribusi Risiko pada Data Bersih")

        st.subheader("Tabel Distribusi")
        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown("**Distribusi Kelas Lesi**")
            st.dataframe(distribution_table(combined, "label"), use_container_width=True)
        with col_d:
            st.markdown("**Distribusi Kelas Risiko**")
            st.dataframe(distribution_table(combined, "risk_label"), use_container_width=True)

        st.subheader("Split Data")
        show_split_comparison(train, train_balanced, val, test)

    with tab_explain:
        show_business_question_answer(combined)

        st.subheader("Visualisasi Pendukung Kesimpulan")
        plot_class_distribution(combined, "Visualisasi Pendukung: Ketidakseimbangan Kelas Lesi")
        plot_risk_distribution(combined, "Visualisasi Pendukung: Proporsi High Risk vs Low Risk")

        st.info(
            "Kesimpulan pada dashboard ini selalu diambil dari data yang sedang dimuat. "
            "Jika CSV diperbarui setelah notebook dijalankan ulang, insight di dashboard juga ikut berubah."
        )

    with tab_model:
        st.subheader("Kesiapan Data untuk Modeling")
        st.markdown(
            """
            **Aturan pencegahan data leakage yang digunakan:**
            - Split train/validation/test dilakukan setelah cleaning dan deduplikasi.
            - Oversampling/undersampling hanya dilakukan pada train set.
            - Validation dan test set tidak diseimbangkan agar merepresentasikan distribusi data sebenarnya.
            - Kolom `label`, `risk_label`, `label_idx`, dan `risk_idx` hanya dipakai sebagai target/evaluasi, bukan fitur input.
            - Input model citra menggunakan `image_path`; label tidak boleh masuk ke tensor fitur.
            """
        )
        show_metrics(metrics)

        st.subheader("Kolom yang Tidak Boleh Menjadi Fitur Training")
        forbidden_cols = ["label", "risk_label", "label_idx", "risk_idx", "MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
        available_forbidden = [col for col in forbidden_cols if col in combined.columns]
        st.code(", ".join(available_forbidden) if available_forbidden else "Tidak ada kolom target yang terdeteksi.")

    with tab_dictionary:
        st.subheader("Data Dictionary")
        if data_dictionary is not None:
            st.dataframe(data_dictionary, use_container_width=True)
        else:
            st.dataframe(default_data_dictionary(), use_container_width=True)

        st.download_button(
            "Download Data Dictionary Template",
            default_data_dictionary().to_csv(index=False).encode("utf-8"),
            file_name="data_dictionary_template.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
