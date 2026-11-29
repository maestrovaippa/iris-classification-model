import joblib, pandas as pd, streamlit as st

st.set_page_config(page_title="Iris Predictor", page_icon="🌸")
model = joblib.load("data/iris_model.joblib")

st.title("🌸 Iris Flower Predictor")
st.write("Enter measurements in cm. Values must be inside the range of the training data.")

sl = st.number_input("Sepal length (4.3 - 7.9)", min_value=4.3, max_value=7.9, value=5.8, step=0.1)
sw = st.number_input("Sepal width (2.0 - 4.4)", min_value=2.0, max_value=4.4, value=3.0, step=0.1)
pl = st.number_input("Petal length (1.0 - 6.9)", min_value=1.0, max_value=6.9, value=4.0, step=0.1)
pw = st.number_input("Petal width (0.1 - 2.5)", min_value=0.1, max_value=2.5, value=1.2, step=0.1)

if st.button("Predict"):
    row = pd.DataFrame([[sl, sw, pl, pw]],
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])
    st.success(f"Predicted species: {model.predict(row)[0]} (confidence {model.predict_proba(row).max():.0%})")