# app.py (FAQ Chatbot)
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="FAQ Chatbot", layout="centered")
st.title("CodeAlpha - FAQ Chatbot")

# Default FAQs
if "faqs" not in st.session_state:
    st.session_state.faqs = [
        {"q": "What is Artificial Intelligence?", "a": "AI is simulation of human intelligence in machines."},
        {"q": "How do I submit my internship task?", "a": "Upload your code to GitHub and fill the submission form."},
        {"q": "What are the internship perks?", "a": "Offer letter, certificate, LOR, placement support."}
    ]

with st.expander("Add a new FAQ"):
    q_new = st.text_input("Question")
    a_new = st.text_area("Answer")
    if st.button("Add FAQ"):
        if q_new.strip() == "":
            st.warning("Provide a question.")
        else:
            st.session_state.faqs.append({"q": q_new.strip(), "a": a_new.strip() or "No answer."})
            st.success("FAQ added.")

st.write("Current FAQs:")
for i, f in enumerate(st.session_state.faqs):
    st.markdown(f"**Q{i+1}.** {f['q']}  \n**A.** {f['a']}")

user_q = st.text_input("Ask your question here")

if st.button("Get Answer") or user_q:
    if not user_q.strip():
        st.warning("Type a question first.")
    else:
        questions = [f["q"] for f in st.session_state.faqs]
        answers = [f["a"] for f in st.session_state.faqs]

        vectorizer = TfidfVectorizer().fit(questions)
        X = vectorizer.transform(questions)
        user_vec = vectorizer.transform([user_q])
        sims = cosine_similarity(user_vec, X)[0]
        best_idx = sims.argmax()
        best_score = sims[best_idx]
        if best_score < 0.25:
            st.info("No close match found. Rephrase or add as new FAQ.")
            st.caption(f"Top match score: {best_score:.2f}")
        else:
            st.success(answers[best_idx])
            st.caption(f"Match confidence: {best_score:.2f}")
