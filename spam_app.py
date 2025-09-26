import pandas as pd
import string
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

#loading in dataset
@st.cache_data
def load_data():
    df = pd.read_csv("spam.csv", encoding="latin-1")[["v1", "v2"]]
    df.columns = ["label", "message"]
    return df

df = load_data()

# preprocessing
def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

df["clean_message"] = df["message"].apply(preprocess)

#training
vectorizer = TfidfVectorizer(stop_words="english")  
X = vectorizer.fit_transform(df["clean_message"])
y = df["label"].map({"ham": 0, "spam": 1})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)

model = MultinomialNB()
model.fit(X_train, y_train)

#ui
st.title("📧 Just Spam Email Classifier")
st.write("Paste a message below and find out if it's Spam or Ham!")

user_input = st.text_area("Enter your message:")

if st.button("Classify"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter a message.")
    else:
        msg_clean = preprocess(user_input)
        msg_vec = vectorizer.transform([msg_clean])
        pred = model.predict(msg_vec)[0]
        label = "🚨 Spam" if pred == 1 else "✅ Ham (Not Spam)"
        st.subheader(f"Prediction: {label}")



