import streamlit as st
import pickle
import pandas as pd
import random
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download only stopwords
nltk.download("stopwords")

# Load model and vectorizer
model = pickle.load(open("chatbot_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load dataset
df = pd.read_csv("chatbot_by_AI.csv")

# NLP setup
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

# Text preprocessing
def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    words = text.split()      # No word_tokenize()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# Chatbot response
def get_response(user_input):
    clean = clean_text(user_input)

    vector = vectorizer.transform([clean])

    intent = model.predict(vector)[0]

    responses = df[df["intent"] == intent]["response"].tolist()

    if len(responses) > 0:
        return random.choice(responses)
    else:
        return "Sorry, I don't understand your question."

# ---------------- STREAMLIT UI ----------------

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 AI Chatbot")
st.write("Ask me anything!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_input = st.chat_input("Type your message...")

if user_input:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.write(user_input)

    bot_reply = get_response(user_input)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": bot_reply
        }
    )

    with st.chat_message("assistant"):
        st.write(bot_reply)