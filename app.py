import streamlit as st
import pickle
import re


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="EmojiMind AI",
    page_icon="😊",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 1rem;
    }

    .title {
        text-align: center;
        font-size: 50px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 20px;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 25px;
        border-radius: 20px;
        text-align: center;
        margin-top: 20px;
    }

    .emoji {
        font-size: 90px;
    }

    .result-title {
        font-size: 30px;
        font-weight: bold;
    }

    .info-card {
        padding: 20px;
        border-radius: 15px;
        text-align: center;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# LOAD MODEL
# ==================================================

try:

    with open("emoji_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open("emoji_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

except FileNotFoundError:

    st.error(
        "Model files not found. "
        "Please run train_model.py first."
    )

    st.stop()


# ==================================================
# EMOJI DATABASE
# ==================================================

emoji_data = {

    "happy": {
        "emoji": "😊",
        "alternatives": ["😄", "😁", "🥳", "✨"],
        "name": "Happiness"
    },

    "sad": {
        "emoji": "😢",
        "alternatives": ["😭", "😔", "🥺", "💔"],
        "name": "Sadness"
    },

    "love": {
        "emoji": "❤️",
        "alternatives": ["😍", "🥰", "💕", "💖"],
        "name": "Love"
    },

    "angry": {
        "emoji": "😡",
        "alternatives": ["🤬", "😤", "💢", "🔥"],
        "name": "Anger"
    },

    "fear": {
        "emoji": "😨",
        "alternatives": ["😱", "😰", "🫣", "⚠️"],
        "name": "Fear"
    },

    "surprise": {
        "emoji": "😲",
        "alternatives": ["😮", "🤯", "😳", "🙀"],
        "name": "Surprise"
    },

    "celebration": {
        "emoji": "🎉",
        "alternatives": ["🥳", "🏆", "🎊", "👏"],
        "name": "Celebration"
    },

    "food": {
        "emoji": "🍕",
        "alternatives": ["🍔", "🍰", "😋", "🍫"],
        "name": "Food"
    },

    "study": {
        "emoji": "📚",
        "alternatives": ["💻", "✍️", "🧠", "🎓"],
        "name": "Study"
    }
}


# ==================================================
# TEXT CLEANING
# ==================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ==================================================
# HEADER
# ==================================================

st.markdown(
    '<div class="title">😊 EmojiMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Turn your words into the perfect emoji using NLP & Machine Learning 🤖'
    '</div>',
    unsafe_allow_html=True
)


st.divider()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("🧠 About EmojiMind")

    st.write(
        """
        EmojiMind AI analyzes the meaning
        of your text and recommends emojis
        using Natural Language Processing.
        """
    )

    st.divider()

    st.write("### ⚙️ Technology")

    st.write("• Python")
    st.write("• NLP")
    st.write("• TF-IDF")
    st.write("• Logistic Regression")
    st.write("• Streamlit")

    st.divider()

    st.info(
        "B.Tech CSE-AIML Project"
    )


# ==================================================
# INPUT
# ==================================================

st.subheader("✍️ Write Something")

text = st.text_area(
    "Enter your sentence:",
    height=180,
    placeholder=(
        "Example: I finally passed my exam! "
        "I am extremely happy."
    )
)


# ==================================================
# BUTTON
# ==================================================

button = st.button(
    "✨ Recommend Emojis",
    use_container_width=True
)


# ==================================================
# PREDICTION
# ==================================================

if button:

    if not text.strip():

        st.warning(
            "⚠️ Please enter some text first."
        )

    else:

        cleaned = clean_text(text)

        vector = vectorizer.transform(
            [cleaned]
        )


        # ------------------------------------------
        # Prediction
        # ------------------------------------------

        prediction = model.predict(vector)[0]

        probabilities = model.predict_proba(vector)[0]

        classes = model.classes_


        # ------------------------------------------
        # Confidence
        # ------------------------------------------

        confidence = max(probabilities) * 100


        # ------------------------------------------
        # Emoji information
        # ------------------------------------------

        result = emoji_data[prediction]


        st.divider()


        # ------------------------------------------
        # MAIN RESULT
        # ------------------------------------------

        st.markdown(
            f"""
            <div class="result-box">

                <div class="emoji">
                    {result["emoji"]}
                </div>

                <div class="result-title">
                    {result["name"]}
                </div>

                <p>
                    Recommended Emoji
                </p>

            </div>
            """,
            unsafe_allow_html=True
        )


        # ------------------------------------------
        # CONFIDENCE
        # ------------------------------------------

        st.subheader("🎯 AI Confidence")

        st.progress(
            int(confidence)
        )

        st.write(
            f"**{confidence:.2f}% confidence**"
        )


        # ------------------------------------------
        # ALTERNATIVE EMOJIS
        # ------------------------------------------

        st.subheader("✨ More Emoji Suggestions")

        emoji_string = "     ".join(
            result["alternatives"]
        )

        st.markdown(
            f"""
            <div style="
                font-size:50px;
                text-align:center;
                padding:20px;
            ">
                {emoji_string}
            </div>
            """,
            unsafe_allow_html=True
        )


        # ------------------------------------------
        # PROBABILITY CHART
        # ------------------------------------------

        st.subheader("📊 Emotion Analysis")

        probability_dict = {}

        for i, emotion in enumerate(classes):

            probability_dict[emotion] = (
                probabilities[i] * 100
            )


        st.bar_chart(
            probability_dict
        )


        # ------------------------------------------
        # TEXT STATISTICS
        # ------------------------------------------

        st.subheader("📝 Text Statistics")

        col1, col2, col3 = st.columns(3)


        with col1:

            st.metric(
                "Words",
                len(text.split())
            )


        with col2:

            st.metric(
                "Characters",
                len(text)
            )


        with col3:

            st.metric(
                "Predicted Emotion",
                result["name"]
            )


        # ------------------------------------------
        # RESULT DETAILS
        # ------------------------------------------

        st.subheader("🔍 AI Interpretation")

        st.info(
            f"""
            The model detected **{result["name"]}**
            in your sentence.

            Based on this prediction, the best
            matching emoji is **{result["emoji"]}**.
            """
        )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "🤖 EmojiMind AI | NLP + Machine Learning | "
    "B.Tech CSE-AIML Project"
)