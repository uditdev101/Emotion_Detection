from pathlib import Path
import html
import joblib
import streamlit as st
from preprocessing import clean_text
import nltk
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

st.set_page_config(
    page_title="Text Emotion Detection",
    page_icon="😊",
    layout="centered"
)

st.markdown("""
<style>
.stApp {
    background-color: #F5F1E8;
}

h1, h2, h3, .stTextArea label {
    color: #263238 !important;
}

h1 {
    text-align: center;
}

.stTextArea label {
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

BASE_DIR=Path(__file__).resolve().parent
MODEL_PATH=BASE_DIR / "models" / "emotion_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model_data=load_model()

vectorizer=model_data['vectorizer']
model=model_data['model']
emotion_mapping=model_data['emotion_mapping']
stop_words=model_data['stop_words']

reverse_mapping={
    value: key
    for key, value in emotion_mapping.items()
}

emotion_details = {
    'joy': {
        'emoji': '😊',
        'description': 'Expresses happiness, excitement or pleasure.'
    },
    'sadness': {
        'emoji': '😢',
        'description': 'Expresses sorrow, disappointment or loneliness.'
    },
    'anger': {
        'emoji': '😡',
        'description': 'Expresses frustration, irritation or displeasure.'
    },
    'love': {
        'emoji': '❤️',
        'description': 'Expresses affection, care or deep attachment.'
    },
    'fear': {
        'emoji': '😨',
        'description': 'Expresses worry, anxiety or a feeling of danger.'
    },
    'surprise': {
        'emoji': '😲',
        'description': 'Expresses astonishment or an unexpected reaction.'
    }
}

if 'history' not in st.session_state:
    st.session_state.history = []

st.title("😊 Text Emotion Detection")

st.markdown(
    "<p style='text-align:center; color:red;'>"
    "Discover the emotion behind your words using "
    "Machine Learning and Natural Language Processing."
    "</p>",
    unsafe_allow_html=True
)

st.subheader("💡 Try these examples")

sample_sentences=[
    "I am extremely happy today!",
    "I feel lonely and hopeless.",
    "I am so angry right now.",
    "You mean everything to me.",
    "I am afraid of what might happen.",
    "Wow! I never expected this!"
]

for sentence in sample_sentences:
    st.markdown(
        f"<p style='color:blue;'>• {sentence}</p>",
        unsafe_allow_html=True
    )

user_text=st.text_area(
    "Enter your text:",
    placeholder="Example: I am feeling really happy today!",
    height=150
)

if st.button("Analyze Emotion"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        cleaned_text=clean_text(user_text, stop_words)

        if not cleaned_text.strip():
            st.warning("Please enter meaningful text.")

        else:
            text_vector=vectorizer.transform([cleaned_text])
            prediction=model.predict(text_vector)[0]

            predicted_emotion=reverse_mapping[prediction]

            st.session_state.history.append({
                'text': user_text,
                'emotion': predicted_emotion
            })

            st.markdown(
                """
                <div style="
                    background-color: #D9EAD3;
                    color: #274E13;
                    padding: 12px;
                    border-radius: 8px;
                    text-align: center;
                    font-weight: bold;
                    font-size: 18px;
                ">
                    ✓ Emotion Detected!
                </div>
                """,
                unsafe_allow_html=True
            )

            emotion_info=emotion_details[predicted_emotion]

            st.markdown(
                f"""
                <div style="
                    color: #263238;
                    text-align: center;
                    background-color: #E8F0FE;
                    padding: 20px;
                    border-radius: 10px;
                    margin-top: 15px;
                ">
                    <h1>{emotion_info['emoji']}</h1>
                    <h2>{predicted_emotion.upper()}</h2>
                    <p>{emotion_info['description']}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

st.divider()

st.markdown(
    "<h3 style='color:#263238;'>📜 Prediction History</h3>",
    unsafe_allow_html=True
)

if st.button("Clear History"):
    st.session_state.history.clear()

if st.session_state.history:

    for item in reversed(st.session_state.history):

        safe_text=html.escape(item['text'])

        st.markdown(
            f"""
            <p style="color:#263238;">
                <b>Text:</b> {safe_text}
            </p>
            <p style="color:#274E13;">
                <b>Predicted Emotion:</b> {item['emotion'].upper()}
            </p>
            """,
            unsafe_allow_html=True
        )

        st.divider()

else:
    st.info("No predictions yet.")
