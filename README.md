# CodeAlpha_FAQChatbot

A simple NLP-based FAQ chatbot for the CodeAlpha AI Internship (Task 2), built with TF-IDF + cosine similarity and a Streamlit UI.

## How it works
1. FAQs (question/answer pairs) are stored in `faqs.json`.
2. Each FAQ question is cleaned (lowercased, punctuation removed) and converted into a TF-IDF vector.
3. When the user types a question, it's cleaned and vectorized the same way.
4. Cosine similarity finds the closest matching FAQ question.
5. If the similarity score is above a threshold (0.25), the matched answer is shown. Otherwise, a fallback message is shown.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens a browser window with the chat interface.

## Files
- `app.py` — Streamlit app (UI + matching logic)
- `faqs.json` — FAQ dataset (edit/add your own questions & answers here)
- `requirements.txt` — Python dependencies

## Customizing
To use your own FAQs (e.g. about a product or business instead of the internship),
just edit `faqs.json` with your own list of `{"question": ..., "answer": ...}` pairs.
No code changes needed — the app rebuilds the TF-IDF index automatically.

## Next steps for submission
1. Rename this folder/repo to `CodeAlpha_FAQChatbot` and push to GitHub.
2. Record a short screen-recording demo (ask 3-4 questions, show a fallback case too).
3. Post the video on LinkedIn tagging @CodeAlpha with your GitHub link.
4. Submit via the CodeAlpha submission form in your WhatsApp group.
