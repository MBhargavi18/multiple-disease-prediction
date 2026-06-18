import streamlit as st
import pickle
import numpy as np

# Load Models
diabetes_model = pickle.load(open('diabetes_model.sav', 'rb'))
diabetes_scaler = pickle.load(open('diabetes_scaler.sav', 'rb'))

parkinsons_model = pickle.load(open('parkinsons_model.sav', 'rb'))
parkinsons_scaler = pickle.load(open('parkinsons_scaler.sav', 'rb'))

heart_model = pickle.load(open('heart_model.sav', 'rb'))
heart_scaler = pickle.load(open('heart_scaler.sav', 'rb'))

st.set_page_config(
    page_title="Healthcare Disease Prediction System",
    layout="wide"
)

st.title("🏥 Healthcare Disease Prediction System Using AI and Machine Learning")

selected = st.sidebar.selectbox(
    "Select Disease",
    [
        "Diabetes Prediction",
        "Parkinson's Prediction",
        "Heart Disease Prediction"
    ]
)

# ─── Diabetes ────────────────────────────────────────────────────────────────
if selected == "Diabetes Prediction":

    st.header("Diabetes Prediction")

    col1, col2 = st.columns(2)

    with col1:
        Pregnancies = st.text_input("Pregnancies")
        Glucose = st.text_input("Glucose")
        BloodPressure = st.text_input("Blood Pressure")
        SkinThickness = st.text_input("Skin Thickness")

    with col2:
        Insulin = st.text_input("Insulin")
        BMI = st.text_input("BMI")
        DiabetesPedigreeFunction = st.text_input("Diabetes Pedigree Function")
        Age = st.text_input("Age")

    if st.button("Predict Diabetes"):
        fields = [Pregnancies, Glucose, BloodPressure, SkinThickness,
                  Insulin, BMI, DiabetesPedigreeFunction, Age]

        if any(f.strip() == "" for f in fields):
            st.warning("⚠️ Please fill in all fields before predicting.")
        else:
            try:
                data = np.array([[
                    float(Pregnancies),
                    float(Glucose),
                    float(BloodPressure),
                    float(SkinThickness),
                    float(Insulin),
                    float(BMI),
                    float(DiabetesPedigreeFunction),
                    float(Age)
                ]])
                data = diabetes_scaler.transform(data)
                prediction = diabetes_model.predict(data)

                if prediction[0] == 1:
                    st.error("The Person is Diabetic")
                else:
                    st.success("The Person is Not Diabetic")
            except ValueError:
                st.error("❌ Invalid input. Please enter numeric values only.")

# ─── Heart Disease ────────────────────────────────────────────────────────────
if selected == "Heart Disease Prediction":

    st.header("Heart Disease Prediction")

    age = st.text_input("Age")
    sex = st.text_input("Sex (0 = Female, 1 = Male)")
    cp = st.text_input("Chest Pain Type (0-3)")
    trestbps = st.text_input("Resting Blood Pressure")
    chol = st.text_input("Cholesterol")
    fbs = st.text_input("Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False)")
    restecg = st.text_input("Rest ECG (0-2)")
    thalach = st.text_input("Maximum Heart Rate")
    exang = st.text_input("Exercise Induced Angina (1 = Yes, 0 = No)")
    oldpeak = st.text_input("Old Peak")
    slope = st.text_input("Slope (0-2)")
    ca = st.text_input("CA (Number of Major Vessels, 0-3)")
    thal = st.text_input("Thal (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect)")

    if st.button("Predict Heart Disease"):
        fields = [age, sex, cp, trestbps, chol, fbs, restecg,
                  thalach, exang, oldpeak, slope, ca, thal]

        if any(f.strip() == "" for f in fields):
            st.warning("⚠️ Please fill in all fields before predicting.")
        else:
            try:
                data = np.array([[
                    float(age), float(sex), float(cp), float(trestbps), float(chol),
                    float(fbs), float(restecg), float(thalach),
                    float(exang), float(oldpeak), float(slope),
                    float(ca), float(thal)
                ]])
                data = heart_scaler.transform(data)
                prediction = heart_model.predict(data)

                if prediction[0] == 1:
                    st.error("Heart Disease Detected")
                else:
                    st.success("No Heart Disease")
            except ValueError:
                st.error("❌ Invalid input. Please enter numeric values only.")

# ─── Parkinson's ──────────────────────────────────────────────────────────────
if selected == "Parkinson's Prediction":

    st.header("Parkinson's Disease Prediction")

    fo = st.text_input("MDVP:Fo(Hz)")
    fhi = st.text_input("MDVP:Fhi(Hz)")
    flo = st.text_input("MDVP:Flo(Hz)")
    jitter_percent = st.text_input("MDVP:Jitter(%)")
    jitter_abs = st.text_input("MDVP:Jitter(Abs)")
    rap = st.text_input("MDVP:RAP")
    ppq = st.text_input("MDVP:PPQ")
    ddp = st.text_input("Jitter:DDP")
    shimmer = st.text_input("MDVP:Shimmer")
    shimmer_db = st.text_input("MDVP:Shimmer(dB)")
    apq3 = st.text_input("Shimmer:APQ3")
    apq5 = st.text_input("Shimmer:APQ5")
    apq = st.text_input("MDVP:APQ")
    dda = st.text_input("Shimmer:DDA")
    nhr = st.text_input("NHR")
    hnr = st.text_input("HNR")
    rpde = st.text_input("RPDE")
    dfa = st.text_input("DFA")
    spread1 = st.text_input("spread1")
    spread2 = st.text_input("spread2")
    d2 = st.text_input("D2")
    ppe = st.text_input("PPE")

    if st.button("Predict Parkinson's"):
        fields = [fo, fhi, flo, jitter_percent, jitter_abs, rap, ppq, ddp,
                  shimmer, shimmer_db, apq3, apq5, apq, dda, nhr, hnr,
                  rpde, dfa, spread1, spread2, d2, ppe]

        if any(f.strip() == "" for f in fields):
            st.warning("⚠️ Please fill in all fields before predicting.")
        else:
            try:
                data = np.array([[
                    float(fo), float(fhi), float(flo),
                    float(jitter_percent), float(jitter_abs),
                    float(rap), float(ppq), float(ddp),
                    float(shimmer), float(shimmer_db),
                    float(apq3), float(apq5),
                    float(apq), float(dda),
                    float(nhr), float(hnr),
                    float(rpde), float(dfa),
                    float(spread1), float(spread2),
                    float(d2), float(ppe)
                ]])
                data = parkinsons_scaler.transform(data)
                prediction = parkinsons_model.predict(data)

                if prediction[0] == 1:
                    st.error("Parkinson's Disease Detected")
                else:
                    st.success("Healthy Person")
            except ValueError:
                st.error("❌ Invalid input. Please enter numeric values only.")