import json
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


st.set_page_config(
    page_title="CareerIntent AI",
    page_icon="💬",
    layout="centered"
)


@st.cache_resource
def train_model():
    with open("intents.json", "r") as file:
        data = json.load(file)

    texts = []
    labels = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            texts.append(pattern)
            labels.append(intent["tag"])

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2)
    )
    X = vectorizer.fit_transform(texts)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)

    return model, vectorizer, data


def detect_response_type(user_input):
    text = user_input.lower()

    if any(phrase in text for phrase in [
        "attach", "document", "documents", "cv", "transcript",
        "file", "send with", "include"
    ]):
        return "documents"

    if any(phrase in text for phrase in [
        "follow up", "follow-up", "follow", "reply again",
        "no response", "did not reply", "haven't replied", "after email"
    ]):
        return "follow_up"

    if any(phrase in text for phrase in [
        "mistake", "mistakes", "avoid", "wrong", "bad",
        "what not to do", "common errors"
    ]):
        return "mistakes"

    if any(phrase in text for phrase in [
        "example", "sample", "template", "show me", "give me one"
    ]):
        return "examples"

    if any(phrase in text for phrase in [
        "step", "steps", "how to", "process", "start",
        "where to begin", "what should i do"
    ]):
        return "steps"

    return "overview"

def is_new_topic(user_input):
    text = user_input.lower().strip()

    casual_phrases = [
        "how are you",
        "how r u",
        "what's up",
        "whats up",
        "who are you",
        "hello",
        "hi",
        "hey",
        "thanks",
        "thank you"
    ]

    return text in casual_phrases

def is_greeting(user_input):
    text = user_input.lower().strip()

    greetings = [
        "hi", "hello", "hey",
        "how are you", "how r you",
        "what's up", "whats up",
        "who are you"
    ]

    return text in greetings

def get_response(user_input, model, vectorizer, data):
    # 🎯 Hard override for greetings
    if is_greeting(user_input):
        st.session_state.last_intent = "greeting"

        for intent in data["intents"]:
            if intent["tag"] == "greeting":
                return intent["responses"]["overview"]
    
    text = user_input.lower()

    X_input = vectorizer.transform([user_input])
    predicted_tag = model.predict(X_input)[0]
    confidence = max(model.predict_proba(X_input)[0])

    response_type = detect_response_type(user_input)

    follow_up_words = [
        "what should i",
        "should i",
        "can i",
        "do i",
        "what about",
        "how about",
        "what next",
        "next",
        "example",
        "sample",
        "attach",
        "follow up",
        "mistake",
        "avoid",
        "it",
        "that",
        "this"
    ]

    is_follow_up = any(word in text for word in follow_up_words)

    # 🔄 Topic reset first
    if is_new_topic(user_input):
        if "last_intent" in st.session_state:
            del st.session_state.last_intent

    # 🧠 Then decide intent
    if "last_intent" in st.session_state:
        if is_follow_up and confidence < 0.45:
            predicted_tag = st.session_state.last_intent
    elif confidence < 0.20:
        return "I’m not fully sure, but I can help with resumes, interviews, LinkedIn, GitHub projects, and PhD outreach."

    st.session_state.last_intent = predicted_tag

    for intent in data["intents"]:
        if intent["tag"] == predicted_tag:
            responses = intent["responses"]

            if response_type in responses:
                return responses[response_type]

            return responses["overview"]

    return "Sorry, I do not understand that yet."

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #F8FAFC 0%, #EEF2FF 100%);
    }

    .block-container {
        padding-top: 2rem;
        max-width: 850px;
    }

    h1 {
        font-size: 3rem !important;
        font-weight: 800 !important;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }

    .subtitle {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }

    .hero-card {
        background: white;
        padding: 1.5rem;
        border-radius: 22px;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
        border: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
    }

    .badge {
        display: inline-block;
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        background: #DBEAFE;
        color: #1D4ED8;
        font-weight: 600;
        font-size: 0.8rem;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }

    .stChatMessage {
        border-radius: 18px;
        padding: 0.6rem;
    }

    [data-testid="stChatMessageContent"] {
        font-size: 1rem;
        line-height: 1.6;
    }

    .footer {
        text-align: center;
        color: #64748B;
        font-size: 0.85rem;
        margin-top: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

model, vectorizer, data = train_model()

with st.sidebar:
    st.title("⚙️ CareerIntent AI")
    st.write("A free context-aware chatbot built with Streamlit and scikit-learn.")
    st.divider()

    st.subheader("Try asking:")

    examples = [
        "How do I email a professor?",
        "What should I attach?",
        "Give me an example",
        "What mistakes should I avoid?",
        "Help me improve my resume",
        "Give me interview tips",
        "How can I improve my LinkedIn?",
        "What GitHub project should I build?"
    ]

    for ex in examples:
        if st.button(ex):
            st.session_state.pending_input = ex

    st.divider()

    if st.button("🧹 Clear chat"):
        st.session_state.messages = []
        if "last_intent" in st.session_state:
            del st.session_state.last_intent
        st.rerun()

    st.caption("No paid API. No LLM subscription. Intent classification + conversation memory.")

st.markdown(
    """
    <div class="hero-card">
        <h1>💬 CareerIntent AI</h1>
        <p class="subtitle">
            A free context-aware chatbot for resume, interview, LinkedIn, GitHub, and PhD outreach guidance.
        </p>
        <span class="badge">Free</span>
        <span class="badge">No API Key</span>
        <span class="badge">scikit-learn</span>
        <span class="badge">Streamlit</span>
        <span class="badge">Context-Aware</span>
    </div>
    """,
    unsafe_allow_html=True
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        (
            "assistant",
            "Hi! I’m CareerIntent AI. Ask me about resumes, interviews, LinkedIn, GitHub projects, or PhD professor outreach."
        )
    ]

user_input = st.chat_input("Ask me something...")

if "pending_input" in st.session_state:
    user_input = st.session_state.pending_input
    del st.session_state.pending_input

if user_input:
    st.session_state.messages.append(("user", user_input))

    bot_response = get_response(user_input, model, vectorizer, data)

    st.session_state.messages.append(("assistant", bot_response))

for sender, message in st.session_state.messages:
    with st.chat_message(sender):
        st.write(message)

st.markdown(
    """
    <div class="footer">
        Built as a lightweight context-aware ML chatbot project for career guidance.
    </div>
    """,
    unsafe_allow_html=True
)