import streamlit as st
import pickle
import re

# Load model
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

def wordopt(text):
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d', '', text)
    text = re.sub(r'\n', '', text)
    return text

st.title("Fake News Detection")

news = st.text_area("Enter News Article")

if st.button("Check News"):
    cleaned_news = wordopt(news)
    vector = vectorizer.transform([cleaned_news])
    prediction = model.predict(vector)

    if prediction[0] == 0:
        st.error("🚨 FAKE News")
    else:
        st.success("✅ GENUINE News")