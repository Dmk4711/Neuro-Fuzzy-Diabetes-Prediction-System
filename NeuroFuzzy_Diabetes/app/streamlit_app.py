import sys
import os
import streamlit as st
import numpy as np
import tensorflow as tf

# --- Page Configuration (Must be the first Streamlit command) ---
st.set_page_config(
    page_title="Neuro-Fuzzy Diabetes Predictor",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for Decoration ---
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# A simple way to inject CSS without a separate file
st.markdown("""
<style>
/* Main button style */
div.stButton > button:first-child {
    background-color: #4CAF50;
    color: white;
    font-size: 20px;
    padding: 10px 24px;
    border-radius: 8px;
    border: none;
    transition: background-color 0.3s;
}
div.stButton > button:first-child:hover {
    background-color: #45a049;
}

/* Style for metric labels */
.stMetric > div > div > div {
    font-size: 1.2rem;
    font-weight: bold;
}

/* Style for metric values */
.stMetric > div > div > div:nth-child(2) {
    font-size: 2.5rem;
}
</style>
""", unsafe_allow_html=True)


# --- Python Logic (No changes here) ---
# Add the 'src' directory to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from hybrid_neuro_fuzzy import hybrid_predict_with_details

@st.cache_resource
def load_trained_model():
    """Loads the pre-trained Keras model."""
    try:
        model_path = os.path.join('results', 'diabetes_model.h5')
        model = tf.keras.models.load_model(model_path)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.error("Please ensure you have run 'python src/main.py' to train and save the model first.")
        return None

model = load_trained_model()


# --- Streamlit UI with Decorations ---
st.title("🧠 Neuro-Fuzzy Diabetes Prediction System")
st.markdown("##### An interactive AI model that combines a Neural Network with Fuzzy Logic for a more nuanced diagnosis.")
st.divider()

# Sidebar for user inputs with enhanced design
with st.sidebar:
    st.header("📋 Patient Data")
    st.markdown("Adjust the sliders to match the patient's vitals.")
    
    glucose = st.slider("🩸 Glucose (concentration)", 50, 200, 110)
    bmi = st.slider("⚖️ BMI (Body Mass Index)", 10.0, 50.0, 24.0, 0.1)
    age = st.slider("🧑 Age (years)", 20, 80, 30)

    predict_button = st.button("Get Prediction", use_container_width=True)


# Main panel for displaying results
if predict_button:
    if model:
        with st.spinner('🤖 Analyzing Patient Data...'):
            dummy_input = np.zeros((1, 8))
            dummy_input[0, 1] = glucose / 200.0
            dummy_input[0, 5] = bmi / 50.0
            dummy_input[0, 7] = age / 80.0

            results = hybrid_predict_with_details(model, dummy_input)

            st.header("📈 Prediction Results")
            
            # Use columns for a cleaner layout
            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Final Diagnosis")
                if results["binary_prediction"] == 1:
                    st.error("### Prediction: Diabetic")
                    st.warning("Please consult a healthcare professional for a formal diagnosis.")
                else:
                    st.success("### Prediction: Non-Diabetic")
                    st.info("This is a prediction based on the model and not a medical diagnosis.")

            with col2:
                st.subheader("Component Scores")
                st.metric(label="Neural Network Score", value=f"{results['nn_score']:.2f}")
                st.metric(label="Fuzzy Logic Score", value=f"{results['fuzzy_score']:.2f}")
            
            with col3:
                st.subheader("Overall Risk")
                st.metric(label="Final Risk Score", value=f"{results['final_score']:.2f}")
                st.progress(results['final_score'])
                st.caption("A score > 0.5 indicates a higher risk of diabetes.")

    else:
        st.error("Model not loaded. Cannot make a prediction.")
else:
    st.info("Adjust the patient data in the sidebar and click 'Get Prediction' to see the results.")

    

