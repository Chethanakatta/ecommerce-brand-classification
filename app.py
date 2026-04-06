import streamlit as st
import pickle
import re
import string
import pandas as pd

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

st.title("🛒 E-commerce Product Brand Prediction")

# ==================================
# USER INPUT
# ==================================
product = st.text_input("Product Name")
price = st.number_input("Price", min_value=0.0)
rating = st.number_input("Rating", min_value=0.0, max_value=5.0)
reviews = st.number_input("Reviews", min_value=0)
review_votes = st.number_input("Review Votes", min_value=0)

# ==================================
# PREDICTION
# ==================================
if st.button("Predict Brand"):
    if product:
        cleaned = clean_text(product)

        combined = f"{cleaned} {price} {rating} {reviews} {review_votes}"

        vector = vectorizer.transform([combined])
        prediction = model.predict(vector)[0]

        st.success(f"Predicted Brand: {prediction}")
    else:
        st.warning("Enter product name")

# ==================================
# SHOW DATASET OUTPUT
# ==================================
st.subheader("📊 Dataset Predictions")

try:
    df = pd.read_csv("final_output.csv")
    st.dataframe(df.head(50))
except:
    st.info("Run train.py first")