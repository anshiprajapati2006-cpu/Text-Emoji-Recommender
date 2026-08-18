import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# --------------------------------------------------
# TRAINING DATA
# --------------------------------------------------

texts = [

    # Happy
    "I am very happy today",
    "This is an amazing day",
    "I feel great",
    "I am so excited",
    "What a wonderful experience",
    "I am feeling awesome",
    "Today was fantastic",
    "I am really glad",
    "This made me smile",
    "I am enjoying my day",

    # Sad
    "I am feeling sad",
    "I feel lonely",
    "Today was a bad day",
    "I am very upset",
    "I feel terrible",
    "I am crying",
    "I miss my friends",
    "I am feeling depressed",
    "Nothing is going right",
    "I feel broken",

    # Love
    "I love you",
    "You are very special to me",
    "I really love this person",
    "I am in love",
    "She is beautiful",
    "He is my favorite person",
    "Love makes me happy",
    "I care about you",
    "You mean everything to me",
    "I have strong feelings",

    # Anger
    "I am very angry",
    "This makes me furious",
    "I hate this",
    "I am extremely annoyed",
    "Stop irritating me",
    "This is making me angry",
    "I am frustrated",
    "I cannot tolerate this",
    "This is so annoying",
    "I am mad",

    # Fear
    "I am scared",
    "I am afraid",
    "This is frightening",
    "I feel nervous",
    "I am terrified",
    "I am worried",
    "Something bad might happen",
    "I am feeling anxious",
    "This situation scares me",
    "I am really nervous",

    # Surprise
    "Wow I did not expect that",
    "I am completely surprised",
    "This is unbelievable",
    "I cannot believe it",
    "What a surprise",
    "That was unexpected",
    "I am shocked",
    "This surprised me",
    "I never thought this would happen",
    "Oh my god",

    # Celebration
    "We won the competition",
    "Happy birthday",
    "Congratulations",
    "We finally did it",
    "Today is a celebration",
    "I got selected",
    "I passed my exam",
    "We won the match",
    "This deserves a celebration",
    "I got my dream job",

    # Food
    "The food is delicious",
    "I am hungry",
    "I want pizza",
    "This cake is amazing",
    "I love eating",
    "The restaurant has great food",
    "I want something tasty",
    "This burger is delicious",
    "I am craving chocolate",
    "Dinner was amazing",

    # Study
    "I have an exam tomorrow",
    "I need to study",
    "I am preparing for my exam",
    "I have lots of homework",
    "I need to complete my assignment",
    "I am studying computer science",
    "I have to revise today",
    "My exam preparation is going well",
    "I am doing my project",
    "I need to focus on studies"
]


labels = [

    "happy", "happy", "happy", "happy", "happy",
    "happy", "happy", "happy", "happy", "happy",

    "sad", "sad", "sad", "sad", "sad",
    "sad", "sad", "sad", "sad", "sad",

    "love", "love", "love", "love", "love",
    "love", "love", "love", "love", "love",

    "angry", "angry", "angry", "angry", "angry",
    "angry", "angry", "angry", "angry", "angry",

    "fear", "fear", "fear", "fear", "fear",
    "fear", "fear", "fear", "fear", "fear",

    "surprise", "surprise", "surprise", "surprise", "surprise",
    "surprise", "surprise", "surprise", "surprise", "surprise",

    "celebration", "celebration", "celebration", "celebration",
    "celebration", "celebration", "celebration", "celebration",
    "celebration", "celebration",

    "food", "food", "food", "food", "food",
    "food", "food", "food", "food", "food",

    "study", "study", "study", "study", "study",
    "study", "study", "study", "study", "study"
]


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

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


cleaned_texts = [
    clean_text(text)
    for text in texts
]


# --------------------------------------------------
# TF-IDF
# --------------------------------------------------

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)


X = vectorizer.fit_transform(cleaned_texts)


# --------------------------------------------------
# MACHINE LEARNING MODEL
# --------------------------------------------------

model = LogisticRegression(
    max_iter=2000
)


model.fit(X, labels)


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

with open("emoji_model.pkl", "wb") as file:
    pickle.dump(model, file)


with open("emoji_vectorizer.pkl", "wb") as file:
    pickle.dump(vectorizer, file)


print("-----------------------------------")
print("Emoji Recommender Model Trained!")
print("-----------------------------------")
print("Model saved successfully.")
print("emoji_model.pkl created.")
print("emoji_vectorizer.pkl created.")