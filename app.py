import streamlit as st 
import joblib
import numpy as np

# Load model
@st.cache_resource
def load_model():
    rf = joblib.load('model/random_forest.pkl')
    le = joblib.load('model/label_encoder.pkl')
    symptoms = joblib.load('model/symptom_list.pkl')
    return rf, le, symptoms

rf, le, symptoms_list = load_model()

# Page configuration
st.set_page_config(
    page_title="Symptoms Checker",
    layout="centered"
)

st.title("Medical Symptom Checker")
st.caption("Powered by RF (Random Forest)")

st.markdown("---")

# Symptom selection
st.subheader("Select your symptoms")

display_names = [s.replace('_', ' ').title()
                 for s in symptoms_list]
name_map = dict(zip(display_names, symptoms_list))

selected_display = st.multiselect(
    "Select all that apply:",
    options=display_names,
    placeholder="Type to search symptoms..."
)

# Predict
if st.button("Analyse symptoms", type="primary"):
    if len(selected_display) <2:
        st.error("Please select at least 2 symptoms.")
    else:
        selected_raw = [name_map[d] for d in selected_display]
        # Input vector
        x = np.array([
            1 if s in selected_raw else 0
            for s in symptoms_list
        ]).reshape(1, -1)

        # Top 3 predictions with probabilities
        proba = rf.predict_proba(x)[0]
        top3_idx = proba.argsort()[-3:][::-1]

        st.markdown("---")
        st.subheader("Results")

        for rank, idx in enumerate(top3_idx):
            disease = le.classes_[idx]
            confidence = proba[idx] * 100
            ranking = ["1/", "2/", "3/"][rank]
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"{ranking} **{disease}**")
            with col2:
                st.markdown(f"`{confidence:.1f}%`")
            st.progress(confidence / 100)

        st.markdown("---")
