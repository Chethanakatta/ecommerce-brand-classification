import pandas as pd
import re
import string
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

print("🚀 Training Started...")

# Load dataset
df = pd.read_csv("product.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower()

# Select all required columns
df = df[['product name', 'brand name', 'price', 'rating', 'reviews', 'review votes']].dropna()

# Rename columns
df.rename(columns={
    'product name': 'product_name',
    'brand name': 'brand',
    'review votes': 'review_votes'
}, inplace=True)

print("✅ Columns Loaded")

# ==========================================
# TEXT CLEANING
# ==========================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.strip()

df['clean_text'] = df['product_name'].apply(clean_text)

# ==========================================
# COMBINE ALL FEATURES
# ==========================================
df['combined'] = (
    df['clean_text'] + " " +
    df['price'].astype(str) + " " +
    df['rating'].astype(str) + " " +
    df['reviews'].astype(str) + " " +
    df['review_votes'].astype(str)
)

# ==========================================
# FEATURES & LABEL
# ==========================================
X = df['combined']
y = df['brand']   # Predicting Brand

# ==========================================
# TF-IDF
# ==========================================
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_tfidf = vectorizer.fit_transform(X)

# ==========================================
# MODEL
# ==========================================
model = LogisticRegression(max_iter=200)
model.fit(X_tfidf, y)

print("✅ Model Trained")

# ==========================================
# PREDICTIONS
# ==========================================
df['predicted_brand'] = model.predict(X_tfidf)

# Save output
df.to_csv("final_output.csv", index=False)
print("📁 final_output.csv saved")

# Save model
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Done!")