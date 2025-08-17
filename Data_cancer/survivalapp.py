import streamlit as st
import joblib
import pandas as pd 
from utils import custom_binning, MultiColumnLabelEncoder, CoxPHWrapper

def interpret_hazard(hazard_value):
    if hazard_value < 0.7:
        return "Your predicted risk is lower than average, suggesting a lower chance of relapse."
    elif 0.7 <= hazard_value <= 1.3:
        return "Your predicted risk is about average compared to similar patients."
    else:
        return "Your predicted risk is higher than average, suggesting a higher chance of relapse."

# Load pipeline
pipeline = joblib.load("cox_pipeline.pkl")

st.title("Relapse Prediction App")

# --- Input fields ---
age = st.number_input("Age", 18, 100, 50)
surgery = st.selectbox("Type of Breast Surgery", ["Mastectomy", "Breast Conserving"])
lymph_nodes_examined_positive = st.number_input("No of Lymph",min_value=0, step=1)
nottingham_prognostic_index = st.number_input("Nottingham Prognostic Index",1, 4)
er_status_ihc = st.selectbox("ER Status IHC Type", ["Positive", "Negative"])
menopausal_state = st.selectbox("Menopausal State", ["Pre", "Post"])
neoplasm_histologic_grade = st.number_input("Neoplasm Histologic Grade", 1, 3)
pr_status = st.selectbox("PR Status", ["Positive", "Negative"])
her2_snp6 = st.selectbox("HER2 status measured by SNP6", ["Loss", "Neutral", "Gain"])
tumor_size = st.number_input("Tumor Size", min_value=0, step=1)
tumor_stage = st.number_input("Tumor Stage", 1, 4)
tumor_subtype = st.selectbox("Tumor Other Histologic Subtype", ["Ductal/NST", "Mixed", "Lobular"])
her2_status = st.selectbox("HER2 Status", ["Positive", "Negative"])
er_status = st.selectbox("ER Status", ["Positive", "Negative"])
chemotherapy = st.selectbox("Chemotherapy", ["Yes", "No"])

# --- Button to trigger prediction ---
if st.button("Predict"):
    input_data = pd.DataFrame([{
        "Age": age,
        "Type_of_Breast_Surgery": surgery,
        "Lymph_nodes_examined_positive": lymph_nodes_examined_positive,
        "Nottingham_prognostic_index": nottingham_prognostic_index,
        "ER_status_measured_by_IHC": er_status_ihc,
        "Inferred_Menopausal_State": menopausal_state,
        "Neoplasm_Histologic_Grade": neoplasm_histologic_grade,
        "PR_Status": pr_status,
        "HER2_status_measured_by_SNP6": her2_snp6,
        "Tumor_Size": tumor_size,
        "Tumor_Stage": tumor_stage,
        "Tumor_Other_Histologic_Subtype": tumor_subtype,
        "HER2_Status": her2_status,
        "ER_Status": er_status,
        "Chemotherapy": chemotherapy
    }])

    try:
        # Transform with preprocessing pipeline (excluding Cox step)
        X_processed = pipeline[:-1].transform(input_data)

        # Predict hazard
        prediction = pipeline.named_steps["cox"].predict(X_processed)
        hazard_value = float(prediction[0])

        # Interpret the hazard value
        explanation = interpret_hazard(hazard_value)

        # Show results
        st.success(f" Predicted Risk Score: {hazard_value:.3f}")
        st.info(explanation)

    except Exception as e:
        st.error(f" Error: {e}")


