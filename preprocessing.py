"""
Text preprocessing module for spam detection.
This module contains the same preprocessing logic used during model training.
"""
import re
# from autocorrect import Speller  # Disabled for speed - autocorrect is too slow
from emoji import demojize
from contractions import fix
from textacy.preprocessing.remove import accents
from nltk.stem import SnowballStemmer, WordNetLemmatizer

# Initialize preprocessing tools
# speller = Speller()  # Disabled for speed - autocorrect is too slow
stem = SnowballStemmer("english")
lem = WordNetLemmatizer()

# Hardcoded stopwords (avoid NLTK downloads)
stopword = set([
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up","down",
    "in","out","on","off","over","under","again","further","then","once","here",
    "there","when","where","why","how","all","any","both","each","few","more",
    "most","other","some","such","no","nor","not","only","own","same","so",
    "than","too","very","s","t","can","will","just","don","should","now"
])


def text_pre_processing(text):
    """
    Preprocess text for spam detection.
    
    Args:
        text: Input text string
        
    Returns:
        Preprocessed text string
    """
    text = str(text).lower()
    # text = speller(text)  # Disabled for speed - autocorrect is too slow
    text = demojize(text)
    text = fix(text)
    text = accents(text)
    text = re.sub(r"[^a-z0-9]", " ", text)

    words = text.split()  # simple tokenization
    cleaned_words = [lem.lemmatize(stem.stem(word)) for word in words if word not in stopword]

    return " ".join(cleaned_words)

