"""
CodeAlpha Task 2: FAQ Chatbot
A simple NLP-based FAQ chatbot using TF-IDF + cosine similarity.

Run with:
    streamlit run app.py
"""

import json
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Load FAQ data ----------
@st.cache_data
def load_faqs(path="faqs.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ---------- Preprocessing ----------
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------- Build TF-IDF index ----------
@st.cache_resource
def build_index(faqs):
    questions = [clean_text(item["question"]) for item in faqs]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(questions)
    return vectorizer, matrix

def get_best_answer(user_query, faqs, vectorizer, matrix, threshold=0.3):
    cleaned = clean_text(user_query)
    query_vec = vectorizer.transform([cleaned])
    sims = cosine_similarity(query_vec, matrix).flatten()
    best_idx = sims.argmax()
    best_score = sims[best_idx]

    if best_score < threshold:
        return (
            "I'm not sure I understand. Could you rephrase your question? "
            "You can also contact services@codealpha.tech for help.",
            best_score,
            None,
        )
    return faqs[best_idx]["answer"], best_score, faqs[best_idx]["question"]

# ---------- Streamlit UI ----------
st.set_page_config(page_title="CodeAlpha Internship FAQ Bot", page_icon="🤖")
st.title("🤖 CodeAlpha Internship FAQ Chatbot")
st.caption("Ask me anything about the CodeAlpha internship program!")

faqs = load_faqs()
vectorizer, matrix = build_index(faqs)

# Sidebar: show all FAQs
with st.sidebar:
    st.header("📋 Available FAQ Topics")
    for item in faqs:
        st.markdown(f"- {item['question']}")

# Chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me a question about the CodeAlpha internship."}
    ]

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat input
user_input = st.chat_input("Type your question here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    answer, score, matched_q = get_best_answer(user_input, faqs, vectorizer, matrix)

    with st.chat_message("assistant"):
        st.markdown(answer)
        if matched_q:
            st.caption(f"Matched FAQ: \"{matched_q}\" (confidence: {score:.2f})")

    st.session_state.messages.append({"role": "assistant", "content": answer})
