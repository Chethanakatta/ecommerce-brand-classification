# 🛒 E-commerce Brand Prediction (NLP + Machine Learning)

## 📌 Overview

This project predicts the **brand of a product** using Natural Language Processing and Machine Learning techniques.

It uses product-related features like:

* Product Name
* Price
* Rating
* Reviews
* Review Votes

## 🚀 Features

* Text preprocessing (cleaning + normalization)
* TF-IDF vectorization
* Logistic Regression model
* Streamlit web application
* Real-time prediction
* Dataset prediction visualization

## 🛠 Tech Stack

* Python
* Pandas
* Scikit-learn
* Streamlit
* NLP (TF-IDF)
* Pickle

## 📂 Project Structure

```bash
app.py
train_model.py
product.csv
model.pkl
vectorizer.pkl
final_output.csv
```

## ⚙️ Installation

```bash
git clone https://github.com/your-username/ecommerce-brand-prediction-end-to-end-ml.git
cd ecommerce-brand-prediction-end-to-end-ml
pip install -r requirements.txt
```

## ▶️ Run Application

```bash
streamlit run app.py
```

## 📊 Model Details

* Algorithm: Logistic Regressionsu
* Vectorizer: TF-IDF (max_features=5000)

## 🎯 Input Features

* Product Name
* Price
* Rating
* Reviews
* Review Votes

## 💡 Output

Predicted Product Brand

## 📸 UI Preview

<img width="1914" height="1080" alt="image" src="https://github.com/user-attachments/assets/b0fffd4c-c973-4458-a08a-8506b83d4ae6" />


## 📌 Future Improvements

* Use Deep Learning (BERT)
* Add Product Category Prediction
* Deploy on Cloud (Render / Streamlit Cloud)


