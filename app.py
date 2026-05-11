# app.py
# Aplikasi Deteksi Fraud dengan Random Forest dan XGBoost + SMOTE
# Kesesuaian dengan POJK 11/2022:
# - Pasal 5: Manajemen Risiko TI (deteksi dini fraud)
# - Pasal 6: Ketahanan Siber (recall tinggi untuk meminimalkan false negative)
# - Pasal 25: Pelaporan (dashboard metrik performa)

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
from sklearn.metrics import confusion_matrix, classification_report

# Konfigurasi halaman
st.set_page_config(page_title="Fraud Detection System", layout="wide")
st.title("🔍 Financial Fraud Detection System")
st.caption("Powered by Random Forest & XGBoost + SMOTE | Berdasarkan POJK 11/2022")

# Load model dan artifacts
@st.cache_resource
def load_models():
    rf = joblib.load('models/rf_smote.pkl')
    xgb = joblib.load('models/xgb_smote.pkl')
    scaler = joblib.load('models/scaler.pkl')
    features = joblib.load('models/feature_names.pkl')
    return rf, xgb, scaler, features

rf_model, xgb_model, scaler, feature_names = load_models()

# Sidebar: Pemilihan model
st.sidebar.header("⚙️ Konfigurasi")
model_choice = st.sidebar.selectbox(
    "Pilih Model Deteksi",
    ["XGBoost + SMOTE", "Random Forest + SMOTE"],
    help="XGBoost lebih unggul recall, RF lebih stabil"
)

# Tampilkan penjelasan model
if model_choice == "XGBoost + SMOTE":
    st.sidebar.info("✅ **XGBoost + SMOTE** direkomendasikan untuk recall tinggi (menangkap hampir semua fraud).")
    model = xgb_model
else:
    st.sidebar.info("✅ **Random Forest + SMOTE** lebih stabil dan mudah diinterpretasi.")
    model = rf_model

# Tab untuk berbagai mode input
tab1, tab2, tab3 = st.tabs(["📝 Input Manual", "📂 Batch Upload (CSV)", "📊 Evaluasi Model"])

# ---------------------- TAB 1: INPUT MANUAL ----------------------
with tab1:
    st.subheader("Deteksi Fraud per Transaksi")
    col1, col2 = st.columns(2)
    
    with col1:
        trans_type = st.selectbox("Tipe Transaksi", ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'])
        amount = st.number_input("Jumlah (Amount)", min_value=0.0, format="%.2f")
        oldbalanceOrg = st.number_input("Saldo Sumber Sebelum", min_value=0.0)
        newbalanceOrig = st.number_input("Saldo Sumber Sesudah", min_value=0.0)
    
    with col2:
        oldbalanceDest = st.number_input("Saldo Tujuan Sebelum", min_value=0.0)
        newbalanceDest = st.number_input("Saldo Tujuan Sesudah", min_value=0.0)
        predict_btn = st.button("🔍 Deteksi Penipuan", type="primary")
    
    if predict_btn:
        # Membuat input dictionary sesuai fitur yang diharapkan
        input_dict = {
            'amount': amount,
            'oldbalanceOrg': oldbalanceOrg,
            'newbalanceOrig': newbalanceOrig,
            'oldbalanceDest': oldbalanceDest,
            'newbalanceDest': newbalanceDest,
            'type_PAYMENT': 1 if trans_type == 'PAYMENT' else 0,
            'type_TRANSFER': 1 if trans_type == 'TRANSFER' else 0,
            'type_CASH_OUT': 1 if trans_type == 'CASH_OUT' else 0,
            'type_DEBIT': 1 if trans_type == 'DEBIT' else 0,
            'type_CASH_IN': 1 if trans_type == 'CASH_IN' else 0,
        }
        
        # Pastikan semua fitur ada
        input_df = pd.DataFrame([input_dict])[feature_names]
        input_scaled = scaler.transform(input_df)
        
        pred = model.predict(input_scaled)[0]
        prob = model.predict_proba(input_scaled)[0][1]
        
        if pred == 1:
            st.error(f"⚠️ **FRAUD TERDETEKSI!** Probabilitas: {prob:.2%}")
            st.warning("Rekomendasi: Blokir transaksi dan lakukan investigasi sesuai prosedur anti-fraud bank.")
        else:
            st.success(f"✅ **Transaksi Normal** Probabilitas fraud: {prob:.2%}")

# ---------------------- TAB 2: BATCH UPLOAD ----------------------
with tab2:
    st.subheader("Deteksi Fraud Batch (CSV)")
    uploaded_file = st.file_uploader("Upload file CSV dengan kolom yang sesuai", type=['csv'])
    
    if uploaded_file:
        df_batch = pd.read_csv(uploaded_file)
        st.write("Preview data:", df_batch.head())
        
        # Pastikan semua kolom fitur ada
        missing_cols = set(feature_names) - set(df_batch.columns)
        for col in missing_cols:
            df_batch[col] = 0  # isi dengan 0 jika kolom one-hot tidak ada
        
        df_batch = df_batch[feature_names]
        scaled_batch = scaler.transform(df_batch)
        
        predictions = model.predict(scaled_batch)
        probabilities = model.predict_proba(scaled_batch)[:, 1]
        
        result_df = pd.DataFrame({
            'Prediction': ['Fraud' if p==1 else 'Normal' for p in predictions],
            'Fraud Probability': probabilities
        })
        
        # Tampilkan hasil dengan warna
        st.dataframe(
            result_df.style.applymap(
                lambda x: 'background-color: #ffcccc' if x == 'Fraud' else '',
                subset=['Prediction']
            )
        )
        
        # Statistik
        fraud_count = sum(predictions)
        st.metric("Total Transaksi", len(predictions))
        st.metric("Jumlah Fraud Terdeteksi", fraud_count, 
                  delta=f"{fraud_count/len(predictions):.1%}" if len(predictions)>0 else "0%")
        
        # Tombol download hasil
        csv_result = result_df.to_csv(index=False)
        st.download_button("📥 Download Hasil Deteksi (CSV)", csv_result, "fraud_detection_results.csv")

# ---------------------- TAB 3: EVALUASI MODEL ----------------------
with tab3:
    st.subheader("Evaluasi Performa Model (Data Testing)")
    st.markdown("Metrik ini sesuai dengan kewajiban **pelaporan** dalam POJK 11/2022 Pasal 25 tentang pelaporan insiden siber.")
    
    # Opsi untuk memuat data testing (misalnya dari file yang sudah disiapkan)
    test_file = st.file_uploader("Upload data testing CSV (dengan label 'isFraud')", type=['csv'], key="test")
    
    if test_file:
        df_test = pd.read_csv(test_file)
        # Ekstrak fitur dan label
        if 'isFraud' not in df_test.columns:
            st.error("Data testing harus memiliki kolom 'isFraud' sebagai ground truth.")
        else:
            y_true = df_test['isFraud']
            # Pastikan fitur sesuai
            X_test_df = df_test[feature_names] if all(f in df_test.columns for f in feature_names) else None
            if X_test_df is None:
                st.error("Kolom fitur tidak lengkap. Silakan upload data dengan format yang sama seperti training.")
            else:
                X_test_scaled = scaler.transform(X_test_df)
                y_pred = model.predict(X_test_scaled)
                
                # Hitung metrik
                report = classification_report(y_true, y_pred, output_dict=True)
                cm = confusion_matrix(y_true, y_pred)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Precision (Fraud)", f"{report['1']['precision']:.2%}")
                col2.metric("Recall (Fraud)", f"{report['1']['recall']:.2%}")
                col3.metric("F1-Score (Fraud)", f"{report['1']['f1-score']:.2%}")
                
                # Confusion Matrix
                fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Reds',
                                   labels=dict(x="Predicted", y="True"),
                                   x=['Normal', 'Fraud'], y=['Normal', 'Fraud'])
                st.plotly_chart(fig_cm, use_container_width=True)
                
                st.caption("Recall tinggi = kemampuan menangkap fraud (prioritas utama sesuai POJK)")
                
                # Interpretasi untuk POJK
                if report['1']['recall'] > 0.95:
                    st.success("✅ Recall > 95%: Sistem deteksi memenuhi standar ketahanan siber yang disyaratkan.")
                else:
                    st.warning("⚠️ Recall di bawah 95%: Perlu perbaikan model agar false negative minimal.")

# Footer narasi POJK
st.markdown("---")
st.markdown("""
**Keterkaitan dengan POJK 11/2022**  
- **Pasal 5 (Manajemen Risiko TI)**: Sistem ini membantu bank mengidentifikasi transaksi mencurigakan secara real-time.  
- **Pasal 6 (Ketahanan Siber)**: Dengan recall tinggi, bank dapat mendeteksi hampir seluruh kejadian fraud, meminimalkan kerugian.  
- **Pasal 25 (Pelaporan)**: Dashboard metrik (precision, recall, F1) dapat digunakan sebagai bagian dari laporan kepatuhan kepada OJK.  
""")