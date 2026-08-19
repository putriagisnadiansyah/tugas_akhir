import streamlit as st
import pandas as pd
import numpy as np
import joblib

import plotly.express as px
import plotly.graph_objects as go

from sklearn.metrics import (
    roc_curve,
    auc,
    classification_report,
    confusion_matrix,
    accuracy_score,
)

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
<style>

.main{
    background:#f8f9fa;
}

.stMetric{
    background:white;
    border-radius:10px;
    padding:15px;
    border:1px solid #e0e0e0;
}

</style>
""", unsafe_allow_html=True)

st.title("🏦 Financial Fraud Detection System")

st.caption(
    "Implementasi Machine Learning Berdasarkan POJK No.11/POJK.03/2022"
)

# ==========================================================
# MAPPING TIPE TRANSAKSI
# ==========================================================

TYPE_MAP = {

    "PAYMENT":0,
    "TRANSFER":1,
    "CASH_OUT":2,
    "DEBIT":3,
    "CASH_IN":4

}

# ==========================================================
# LOAD MODEL
# ==========================================================

@st.cache_resource

def load_artifacts():

    rf_model = joblib.load(
        "models/rf_smote.pkl"
    )

    xgb_model = joblib.load(
        "models/xgb_smote.pkl"
    )

    scaler = joblib.load(
        "models/scaler.pkl"
    )

    feature_names = joblib.load(
        "models/feature_names.pkl"
    )

    return (
        rf_model,
        xgb_model,
        scaler,
        feature_names
    )

rf_model,\
xgb_model,\
scaler,\
feature_names = load_artifacts()

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.header("⚙️ Konfigurasi")

model_choice = st.sidebar.selectbox(

    "Pilih Algoritma",

    [

        "XGBoost",

        "Random Forest"

    ]

)

if model_choice == "Random Forest":

    model = rf_model

    prefix = "random_forest"

else:

    model = xgb_model

    prefix = "xgboost"

# ==========================================================
# FEATURE ENGINEERING (MANUAL)
# ==========================================================

def build_features_df(

    trans_type,
    amount,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest,
    step

):

    row = {

        "step":step,

        "amount":amount,

        "oldbalanceOrg":oldbalanceOrg,

        "newbalanceOrig":newbalanceOrig,

        "oldbalanceDest":oldbalanceDest,

        "newbalanceDest":newbalanceDest,

        "orig_balance_diff":
            abs(
                oldbalanceOrg
                -
                newbalanceOrig
                -
                amount
            ),

        "dest_balance_diff":
            abs(
                newbalanceDest
                -
                oldbalanceDest
                -
                amount
            ),

        "amount_to_orig_balance":
            amount/(oldbalanceOrg+1),

        "amount_to_dest_balance":
            amount/(oldbalanceDest+1),

        "orig_zero_after":
            int(
                newbalanceOrig==0
            ),

        "dest_zero_before":
            int(
                oldbalanceDest==0
            ),

        "type_enc":
            TYPE_MAP[
                trans_type
            ]

    }

    df = pd.DataFrame([row])

    return df[
        feature_names
    ]

# ==========================================================
# PREPROCESS CSV
# ==========================================================

def preprocess_batch(df):

    df = df.copy()

    for col in [

        "nameOrig",

        "nameDest",

        "isFlaggedFraud"

    ]:

        if col in df.columns:

            df = df.drop(
                columns=col
            )

    df["orig_balance_diff"] = (

        df["oldbalanceOrg"]

        -

        df["newbalanceOrig"]

        -

        df["amount"]

    ).abs()

    df["dest_balance_diff"] = (

        df["newbalanceDest"]

        -

        df["oldbalanceDest"]

        -

        df["amount"]

    ).abs()

    df["amount_to_orig_balance"] = (

        df["amount"]

        /

        (df["oldbalanceOrg"]+1)

    )

    df["amount_to_dest_balance"] = (

        df["amount"]

        /

        (df["oldbalanceDest"]+1)

    )

    df["orig_zero_after"] = (

        df["newbalanceOrig"]==0

    ).astype(int)

    df["dest_zero_before"] = (

        df["oldbalanceDest"]==0

    ).astype(int)

    if "type" in df.columns:

        df["type_enc"] = (

            df["type"]

            .map(TYPE_MAP)

            .fillna(-1)

            .astype(int)

        )

        df = df.drop(
            columns="type"
        )

    for col in feature_names:

        if col not in df.columns:

            df[col] = 0

    return df[
        feature_names
    ]

# ==========================================================
# TAB
# ==========================================================

tab1, tab2 = st.tabs(

    [

        "🎯 Analisis Real-Time",

        "📊 Analisis CSV"

    ]

)

# ==========================================================
# TAB 1
# ==========================================================

with tab1:

    st.subheader(
        "Input Data Transaksi"
    )

    with st.form(
        "manual_prediction"
    ):

        col1, col2 = st.columns(2)

        with col1:

            trans_type = st.selectbox(

                "Jenis Transaksi",

                list(TYPE_MAP.keys())

            )

            amount = st.number_input(

                "Amount",

                min_value=0,

                value=0

            )

            oldbalanceOrg = st.number_input(

                "Old Balance Origin",

                min_value=0,

                value=0

            )

            newbalanceOrig = st.number_input(

                "New Balance Origin",

                min_value=0,

                value=0

            )

        with col2:

            oldbalanceDest = st.number_input(

                "Old Balance Destination",

                min_value=0,

                value=0

            )

            newbalanceDest = st.number_input(

                "New Balance Destination",

                min_value=0,

                value=0

            )

            step = st.number_input(

                "Step",

                min_value=1,

                value=1

            )

        submit = st.form_submit_button(

            "🔍 Analisis"

        )

    if submit:

        input_df = build_features_df(

            trans_type,

            amount,

            oldbalanceOrg,

            newbalanceOrig,

            oldbalanceDest,

            newbalanceDest,

            step

        )

        input_scaled = scaler.transform(
            input_df
        )

        pred = model.predict(
            input_scaled
        )[0]

        prob = model.predict_proba(
            input_scaled
        )[0][1]
        st.markdown("---")
        st.subheader("📊 Hasil Prediksi")

        colA, colB = st.columns([1.8,1])

        with colA:

            if pred == 1:

                st.error("## ⚠️ TRANSAKSI TERINDIKASI FRAUD")

                st.metric(
                    "Probabilitas Fraud",
                    f"{prob:.2%}"
                )

                st.warning(
                    """
Transaksi memiliki karakteristik yang menyerupai pola fraud sehingga direkomendasikan
untuk dilakukan verifikasi manual sebelum diproses lebih lanjut.
"""
                )

            else:

                st.success("## ✅ TRANSAKSI NORMAL")

                st.metric(
                    "Tingkat Keyakinan",
                    f"{(1-prob):.2%}"
                )

                st.info(
                    """
Model menilai transaksi memiliki pola yang normal dan dapat diproses sesuai
prosedur operasional bank.
"""
                )

        with colB:

            if pred==1:

                cm_demo=np.array([

                    [0,0],

                    [1,1]

                ])

                colorscale=[
                    [0,"#eeeeee"],
                    [1,"#ff9999"]
                ]

            else:

                cm_demo=np.array([

                    [1,1],

                    [0,0]

                ])

                colorscale=[
                    [0,"#eeeeee"],
                    [1,"#99ff99"]
                ]

            fig=go.Figure(

                data=go.Heatmap(

                    z=cm_demo,

                    x=[

                        "Actual Normal",

                        "Actual Fraud"

                    ],

                    y=[

                        "Pred Normal",

                        "Pred Fraud"

                    ],

                    text=[

                        [

                            "TN",

                            "FN"

                        ],

                        [

                            "FP",

                            "TP"

                        ]

                    ],

                    texttemplate="%{text}",

                    colorscale=colorscale,

                    showscale=False

                )

            )

            fig.update_layout(

                height=250,

                margin=dict(

                    l=10,

                    r=10,

                    t=10,

                    b=10

                )

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )

        # ======================================================
        # ANALISIS RISIKO
        # ======================================================

        st.markdown("---")

        st.subheader("🔍 Analisis Faktor Risiko")

        risk=[]

        # Amount

        if amount>=200000:

            risk.append(

                [

                    "Nominal Transaksi",

                    "🔴 Tinggi",

                    f"Rp {amount:,.0f}"

                ]

            )

        elif amount>=50000:

            risk.append(

                [

                    "Nominal Transaksi",

                    "🟡 Sedang",

                    f"Rp {amount:,.0f}"

                ]

            )

        else:

            risk.append(

                [

                    "Nominal Transaksi",

                    "🟢 Rendah",

                    f"Rp {amount:,.0f}"

                ]

            )

        # Jenis transaksi

        if trans_type in [

            "TRANSFER",

            "CASH_OUT"

        ]:

            risk.append(

                [

                    "Jenis Transaksi",

                    "🟡 Sedang",

                    trans_type

                ]

            )

        else:

            risk.append(

                [

                    "Jenis Transaksi",

                    "🟢 Rendah",

                    trans_type

                ]

            )

        # Saldo Pengirim

        if newbalanceOrig==0:

            risk.append(

                [

                    "Saldo Pengirim",

                    "🔴 Tinggi",

                    "Saldo menjadi 0"

                ]

            )

        elif newbalanceOrig<oldbalanceOrg*0.2:

            risk.append(

                [

                    "Saldo Pengirim",

                    "🟡 Sedang",

                    "Saldo berkurang drastis"

                ]

            )

        else:

            risk.append(

                [

                    "Saldo Pengirim",

                    "🟢 Rendah",

                    "Perubahan normal"

                ]

            )

        # Konsistensi

        diff=abs(

            oldbalanceOrg

            -

            newbalanceOrig

            -

            amount

        )

        if diff>100:

            risk.append(

                [

                    "Konsistensi Saldo",

                    "🔴 Tinggi",

                    "Tidak konsisten"

                ]

            )

        else:

            risk.append(

                [

                    "Konsistensi Saldo",

                    "🟢 Rendah",

                    "Konsisten"

                ]

            )

        # Saldo Tujuan

        if newbalanceDest<oldbalanceDest:

            risk.append(

                [

                    "Saldo Tujuan",

                    "🔴 Tinggi",

                    "Tidak konsisten"

                ]

            )

        else:

            risk.append(

                [

                    "Saldo Tujuan",

                    "🟢 Rendah",

                    "Normal"

                ]

            )

        risk_df=pd.DataFrame(

            risk,

            columns=[

                "Faktor",

                "Status",

                "Keterangan"

            ]

        )

        st.dataframe(

            risk_df,

            use_container_width=True,

            hide_index=True

        )

        red=sum("🔴" in r[1] for r in risk)

        yellow=sum("🟡" in r[1] for r in risk)

        green=sum("🟢" in r[1] for r in risk)

        st.markdown("### 📋 Summary Analysis")

        if pred==1:

            st.error(f"""

### Kesimpulan Analisis

Model **{model_choice}** mendeteksi transaksi sebagai **Fraud**.

- 🔴 Risiko Tinggi : **{red}**

- 🟡 Risiko Sedang : **{yellow}**

- 🟢 Risiko Rendah : **{green}**

Rekomendasi:

Lakukan proses **verifikasi manual (KYC)** sebelum transaksi diproses.

""")

        else:

            st.success(f"""

### Kesimpulan Analisis

Model **{model_choice}** mendeteksi transaksi sebagai **Normal**.

- 🔴 Risiko Tinggi : **{red}**

- 🟡 Risiko Sedang : **{yellow}**

- 🟢 Risiko Rendah : **{green}**

Rekomendasi:

Transaksi dapat diproses sesuai prosedur operasional namun tetap dimonitor.

""")

        # ======================================================
        # CONTEXTUAL ANALYSIS
        # ======================================================

        st.markdown("---")

        st.subheader("📖 Contextual Analysis")

        if pred==1:

            st.warning(f"""

Transaksi **{trans_type}** sebesar **Rp {amount:,.0f}**
memiliki karakteristik yang menyerupai pola fraud.

Prediksi ini **belum merupakan keputusan akhir**,
melainkan **early warning system** yang membantu analis fraud
untuk melakukan investigasi lebih lanjut.

Kemungkinan yang terjadi:

✅ True Positive

atau

⚠️ False Positive

""")

        else:

            st.info(f"""

Transaksi **{trans_type}** sebesar **Rp {amount:,.0f}**
dinilai memiliki karakteristik yang normal.

Kemungkinan yang terjadi:

✅ True Negative

atau

❌ False Negative

sehingga monitoring tetap diperlukan.

""")
                    # ======================================================
        # ANALISIS BERDASARKAN POJK
        # ======================================================

        st.markdown("---")
        st.subheader("🏦 Analisis Berdasarkan POJK No.11/POJK.03/2022")

        if pred == 1:

            st.info(f"""

### Kesesuaian dengan POJK No.11/POJK.03/2022

#### 1. Manajemen Risiko

Model berhasil mengidentifikasi transaksi yang berpotensi fraud sehingga dapat
digunakan sebagai **early warning system** dalam proses mitigasi risiko
operasional.

#### 2. Tata Kelola Teknologi Informasi

Keputusan model ditampilkan secara otomatis melalui dashboard sehingga proses
monitoring menjadi lebih efektif.

#### 3. Perlindungan Data

Prediksi dilakukan menggunakan atribut transaksi tanpa memerlukan identitas
nasabah sehingga tetap menjaga kerahasiaan data.

#### 4. Auditabilitas

Seluruh hasil prediksi dapat ditelusuri melalui Metrics, Feature Importance,
Confusion Matrix, serta ROC Curve sehingga proses evaluasi model menjadi lebih
transparan.

""")

        else:

            st.success(f"""

### Kesesuaian dengan POJK No.11/POJK.03/2022

#### 1. Manajemen Risiko

Model mengidentifikasi transaksi sebagai transaksi normal sehingga dapat
membantu mempercepat proses pemeriksaan transaksi.

#### 2. Tata Kelola Teknologi Informasi

Dashboard memberikan informasi hasil prediksi secara otomatis sehingga dapat
mendukung proses monitoring.

#### 3. Perlindungan Data

Dataset yang digunakan merupakan dataset anonim sehingga tidak mengandung data
pribadi nasabah.

#### 4. Auditabilitas

Seluruh proses prediksi dapat dijelaskan melalui visualisasi hasil evaluasi
serta feature importance.

""")

        st.markdown("---")

        st.success("""

## 📌 Kesimpulan

Model machine learning berfungsi sebagai **Decision Support Tool**.

Prediksi yang dihasilkan **bukan merupakan keputusan akhir**, melainkan
rekomendasi awal yang tetap memerlukan proses verifikasi oleh analis fraud
sesuai prosedur operasional bank.

""")
with tab2:

    st.subheader("📊 Analisis Massal Menggunakan File CSV")

    uploaded = st.file_uploader(
        "Upload Dataset CSV",
        type=["csv"]
    )

    if uploaded is not None:

        raw = pd.read_csv(uploaded)

        processed = preprocess_batch(raw)

        scaled = scaler.transform(processed)

        pred = model.predict(scaled)

        prob = model.predict_proba(scaled)[:,1]

        raw["Prediction"] = np.where(
            pred==1,
            "Fraud",
            "Normal"
        )

        raw["Probability"] = (
            prob*100
        ).round(2)

        st.success("Dataset berhasil diproses.")

        c1,c2,c3=st.columns(3)

        c1.metric(
            "Jumlah Data",
            len(raw)
        )

        c2.metric(
            "Fraud",
            int((pred==1).sum())
        )

        c3.metric(
            "Normal",
            int((pred==0).sum())
        )

        st.markdown("---")

        st.subheader("📄 Hasil Prediksi")

        st.dataframe(
            raw,
            use_container_width=True
        )
        # ==========================================================
        # EVALUASI MODEL
        # ==========================================================

        if "isFraud" in raw.columns:

            st.markdown("---")
            st.header("📈 Evaluasi Model")

            y_true = raw["isFraud"]

            acc = accuracy_score(
                y_true,
                pred
            )

            report = classification_report(
                y_true,
                pred,
                output_dict=True
            )

            precision = report["1"]["precision"]
            recall = report["1"]["recall"]
            f1 = report["1"]["f1-score"]

            auc_score = auc(
                *roc_curve(
                    y_true,
                    prob
                )[:2]
            )

            m1,m2,m3,m4,m5 = st.columns(5)

            m1.metric(
                "Accuracy",
                f"{acc:.2%}"
            )

            m2.metric(
                "Precision",
                f"{precision:.2%}"
            )

            m3.metric(
                "Recall",
                f"{recall:.2%}"
            )

            m4.metric(
                "F1-Score",
                f"{f1:.2%}"
            )

            m5.metric(
                "AUC",
                f"{auc_score:.4f}"
            )

            # =====================================
            # CONFUSION MATRIX
            # =====================================

            st.markdown("---")
            st.subheader("📊 Confusion Matrix")

            cm = confusion_matrix(
                y_true,
                pred
            )

            tn, fp, fn, tp = cm.ravel()

            # Dibalik supaya Actual Fraud berada di atas
            cm_display = np.array([
                [fn, tp],
                [tn, fp]
            ])

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm_display,

                    x=[
                        "Pred Normal",
                        "Pred Fraud"
                    ],

                    y=[
                        "Actual Fraud",
                        "Actual Normal"
                    ],

                    text=[
                        [f"FN<br>{fn}", f"TP<br>{tp}"],
                        [f"TN<br>{tn}", f"FP<br>{fp}"]
                    ],

                    texttemplate="%{text}",

                    textfont=dict(size=18),

                    colorscale="Blues",

                    showscale=True
                )
            )

            fig_cm.update_layout(

                height=500,

                xaxis_title="Predicted Class",

                yaxis_title="Actual Class"

            )

            st.plotly_chart(
                fig_cm,
                use_container_width=True
            )

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "True Positive",
                f"{tp:,}"
            )

            c2.metric(
                "True Negative",
                f"{tn:,}"
            )

            c3.metric(
                "False Positive",
                f"{fp:,}"
            )

            c4.metric(
                "False Negative",
                f"{fn:,}"
            )
            
            st.info(f"""
**Interpretasi**

• True Positive : {tp:,} transaksi fraud berhasil dideteksi.

• False Negative : {fn:,} transaksi fraud tidak berhasil dideteksi.
Semakin kecil nilainya semakin baik.

• False Positive : {fp:,} transaksi normal yang salah dianggap fraud.

• True Negative : {tn:,} transaksi normal berhasil dikenali.
""")

            # =====================================
            # ROC CURVE
            # =====================================

            st.markdown("---")
            st.subheader("📈 ROC Curve")

            fpr,tpr,_ = roc_curve(
                y_true,
                prob
            )

            fig = go.Figure()

            fig.add_trace(

                go.Scatter(

                    x=fpr,

                    y=tpr,

                    mode="lines",

                    name=f"AUC = {auc_score:.4f}"

                )

            )

            fig.add_trace(

                go.Scatter(

                    x=[0,1],

                    y=[0,1],

                    mode="lines",

                    line=dict(
                        dash="dash"
                    ),

                    showlegend=False

                )

            )

            fig.update_layout(

                xaxis_title="False Positive Rate",

                yaxis_title="True Positive Rate",

                height=500

            )

            st.plotly_chart(

                fig,

                use_container_width=True

            )
                        # ==========================================================
            # FEATURE IMPORTANCE
            # ==========================================================

            st.markdown("---")
            st.header("📌 Feature Importance")

            if model_choice == "Random Forest":

                fi_path = "reports/random_forest_feature_importance.csv"

            else:

                fi_path = "reports/xgboost_feature_importance.csv"

            try:

                importance = pd.read_csv(fi_path)

                fig_imp = px.bar(

                    importance.head(10),

                    x="importance",

                    y="feature",

                    orientation="h",

                    color="importance",

                    title=f"Top 10 Feature Importance - {model_choice}"

                )

                fig_imp.update_layout(
                    yaxis=dict(categoryorder="total ascending")
                )

                st.plotly_chart(
                    fig_imp,
                    use_container_width=True
                )

                top = importance.iloc[0]

                st.info(f"""
Fitur yang paling berpengaruh pada model **{model_choice}** adalah **{top['feature']}**
dengan nilai importance sebesar **{top['importance']:.4f}**.

Semakin tinggi nilai importance maka semakin besar kontribusi fitur tersebut terhadap
proses klasifikasi transaksi fraud.
""")

            except FileNotFoundError:

                st.warning(
                    "File Feature Importance belum ditemukan. Jalankan train_models.py terlebih dahulu."
                )

            # ==========================================================
            # SUMMARY ANALYSIS
            # ==========================================================

            st.markdown("---")
            st.header("📋 Summary Analysis")

            best_metric = max(
                [
                    ("Accuracy",acc),
                    ("Precision",precision),
                    ("Recall",recall),
                    ("F1-Score",f1),
                    ("AUC",auc_score)
                ],
                key=lambda x:x[1]
            )

            st.success(f"""

Model yang digunakan adalah **{model_choice}**.

Hasil evaluasi menunjukkan:

• Accuracy : **{acc:.2%}**

• Precision : **{precision:.2%}**

• Recall : **{recall:.2%}**

• F1-Score : **{f1:.2%}**

• ROC-AUC : **{auc_score:.4f}**

Metrik terbaik yang diperoleh adalah **{best_metric[0]}**.

""")

            # ==========================================================
            # CONTEXTUAL ANALYSIS
            # ==========================================================

            st.markdown("---")
            st.header("📖 Contextual Analysis")

            if recall >= 0.95:

                st.success("""

Model memiliki kemampuan yang sangat baik dalam mendeteksi transaksi fraud.

Risiko False Negative relatif kecil sehingga model layak digunakan sebagai
early warning system.

""")

            elif recall >= 0.90:

                st.info("""

Model memiliki performa yang baik namun masih terdapat beberapa transaksi fraud
yang berpotensi tidak terdeteksi.

""")

            else:

                st.warning("""

Nilai Recall masih perlu ditingkatkan agar risiko lolosnya transaksi fraud
dapat diminimalkan.

""")

            # ==========================================================
            # ANALISIS POJK
            # ==========================================================

            st.markdown("---")
            st.header("🏦 Analisis Berdasarkan POJK No.11/POJK.03/2022")

            st.markdown(f"""

### Manajemen Risiko

Model mampu membantu proses deteksi dini transaksi yang berpotensi fraud sehingga
dapat mendukung mitigasi risiko operasional.

---

### Tata Kelola Teknologi Informasi

Dashboard mengintegrasikan proses prediksi, evaluasi, visualisasi, dan analisis
dalam satu sistem sehingga mempermudah monitoring.

---

### Perlindungan Data

Dataset PaySim merupakan dataset anonim sehingga tidak mengandung identitas
nasabah.

---

### Auditabilitas

Dashboard menyediakan Metrics, Confusion Matrix, ROC Curve, serta Feature
Importance sehingga proses evaluasi model dapat ditelusuri kembali.

""")

        # ==========================================================
        # DOWNLOAD HASIL
        # ==========================================================

        st.markdown("---")

        csv = raw.to_csv(index=False).encode("utf-8")

        st.download_button(

            label="⬇️ Download Hasil Prediksi",

            data=csv,

            file_name="hasil_prediksi_fraud.csv",

            mime="text/csv"

        )
        st.markdown("---")

st.caption(
    "Financial Fraud Detection System | Random Forest & XGBoost | POJK No.11/POJK.03/2022 | Putri Agisnadiansyah © 2026"
)
        
            