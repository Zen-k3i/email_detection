import pandas as pd
import matplotlib.pyplot as plt
import pickle
import ssl
import nltk

# Download NLTK data (handle SSL issues)
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

# ======================
# Load Data
# ======================
import os
csv_path = 'spam_ham_dataset.csv'  # Try current directory first
if not os.path.exists(csv_path):
    csv_path = '/Users/koukimheng/Downloads/spam_ham_dataset.csv'  # Fallback to Downloads
df = pd.read_csv(csv_path)

# ======================
# Data Preprocessing
# ======================
print("Shape:", df.shape)
df = df.drop_duplicates()
print("After removing duplicates:", df.shape)
print("Missing values:\n", df.isna().sum())

# ======================
# EDA
# ======================
df["label"].value_counts().plot(kind="bar")
plt.show()

# Label statistics
label_counts = df.groupby("label")["text"].count()
print("|" + "-" * 75 + "|")
for idx, value in label_counts.items():
    if idx == 0:
        print("|" + f"There are {value} records of Genuine Message.".center(74) + "|")
    else:
        print("|" + f"There are {value} records of Spam Message.".center(74) + "|")
print("|" + "-" * 75 + "|")

# ======================
# Text Preprocessing
# ======================
# Import preprocessing function from preprocessing module
from preprocessing import text_pre_processing

# Apply preprocessing
df["text"] = df["text"].apply(text_pre_processing)

# ======================
# Feature Engineering
# ======================
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

X = df["text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

bow = CountVectorizer(stop_words="english", strip_accents="unicode")
X_train_bow = bow.fit_transform(X_train)
X_t = bow.transform(X_test)

# ======================
# Model Training
# ======================
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
model.fit(X_train_bow, y_train)

# Save Model & Vectorizer
with open("NaiveBayes.pkl", "wb") as f:
    pickle.dump(model, f)

with open("CountVectorizer.pkl", "wb") as f:
    pickle.dump(bow, f)

# ======================
# Evaluate Model
# ======================
from sklearn.metrics import accuracy_score

Y_pred = model.predict(X_t)
acc = accuracy_score(y_test, Y_pred)
print("Naive Bayes Accuracy:", acc)
