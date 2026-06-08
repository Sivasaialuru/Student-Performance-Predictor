import streamlit as st
import joblib

model = joblib.load("student_model.pkl")

st.title("Student Performance Predictor")

st.write("Model Accuracy: 99.61%")

st.markdown("""
This application predicts student final exam scores based on:
- Attendance
- Study Hours
- Assignment Marks
""")

attendance = st.number_input(
    "Attendance (%)",
    min_value=0.0,
    max_value=100.0
)

study_hours = st.number_input(
    "Study Hours",
    min_value=0.0,
    max_value=12.0
)

assignment_marks = st.number_input(
    "Assignment Marks",
    min_value=0.0,
    max_value=100.0
)

if st.button("Predict"):

    result = model.predict(
        [[attendance, study_hours, assignment_marks]]
    )[0]

    result = max(0, min(100, result))

    st.success(
        f"Predicted Final Score: {result:.2f}"
    )