import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os


st.set_page_config(
    page_title="ECG Anomaly Detection",
    page_icon="🫀",
    layout="wide"
)


@st.cache_resource
def load_ecg_model():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'models', 'ecg_model.h5')
    print(f"Loading model from: {model_path}")
    print(f"File exists: {os.path.exists(model_path)}")
    model = load_model(model_path)
    return model

model = load_ecg_model()


classes = {
    0: ('Normal', '🟢', 'Heart rhythm is normal'),
    1: ('Supraventricular', '🟡', 'Abnormal rhythm above ventricles'),
    2: ('Ventricular', '🔴', 'Abnormal rhythm in ventricles'),
    3: ('Fusion', '🟠', 'Combination of normal and abnormal'),
    4: ('Unknown', '⚪', 'Unclassified rhythm')
}


st.title("🫀 ECG Anomaly Detection")
st.markdown("Upload an ECG signal CSV file to detect cardiac anomalies using Deep Learning")
st.divider()


with st.sidebar:
    st.header("About")
    st.write("This app uses a 1D CNN model trained on the MIT-BIH Arrhythmia Database")
    st.write("**Model Accuracy:** 99.9%")
    st.write("**Dataset:** 362,000+ ECG samples")
    st.divider()
    st.header("Classes")
    for k, v in classes.items():
        st.write(f"{v[1]} **{v[0]}** — {v[2]}")


uploaded_file = st.file_uploader(
    "Upload ECG CSV file",
    type=['csv'],
    help="Upload a CSV file with 187 ECG signal values"
)

if uploaded_file is not None:

   
    data = pd.read_csv(uploaded_file, header=None)
    signal = data.iloc[0, :187].values

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("📈 ECG Signal")
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(signal, color='#2196F3', linewidth=0.8)
        ax.set_xlabel('Time Points')
        ax.set_ylabel('Amplitude')
        ax.set_title('Input ECG Signal')
        ax.grid(True, alpha=0.3)
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#ffffff')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("🔍 Prediction")

        with st.spinner("Analyzing ECG..."):
            input_data = signal.reshape(1, 187, 1)
            prediction = model.predict(input_data, verbose=0)
            predicted_class = int(np.argmax(prediction))
            confidence = float(prediction[0][predicted_class] * 100)

        label, emoji, description = classes[predicted_class]

        if predicted_class == 0:
            st.success(f"{emoji} **{label}**")
        elif predicted_class in [1, 3, 4]:
            st.warning(f"{emoji} **{label}**")
        else:
            st.error(f"{emoji} **{label}**")

        st.metric("Confidence", f"{confidence:.2f}%")
        st.info(f"📋 {description}")

    st.divider()

    st.subheader("📊 Class Probabilities")

    prob_df = pd.DataFrame({
        'Class': [f"{v[1]} {v[0]}" for v in classes.values()],
        'Probability (%)': [float(p * 100)
                            for p in prediction[0]]
    })

    col3, col4 = st.columns([2, 1])

    with col3:
        st.bar_chart(
            prob_df.set_index('Class'),
            color='#2196F3'
        )

    with col4:
        st.dataframe(
            prob_df.style.format({'Probability (%)': '{:.4f}'}),
            hide_index=True
        )

else:
    st.info("👆 Please upload a CSV file to get started")

    st.subheader("How to Use")
    st.markdown("""
    1. Upload a CSV file containing ECG signal values
    2. Each row = one ECG sample (187 time points)
    3. The model will automatically detect the cardiac condition
    4. View the prediction result and confidence score
    """)

    st.subheader("Sample Data Format")
    st.code("0.1, 0.2, 0.15, 0.3, ... (187 values per row)")