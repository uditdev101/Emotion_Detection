import re
import string
import nltk
from nltk.tokenize import word_tokenize

def remove_punc(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def remove_numbers(text):
    return re.sub(r'\d+', '', text)

def remove_emoji(text):
    return text.encode('ascii', 'ignore').decode('ascii')

def clean_text(text, stop_words):
    text = text.lower()
    text = remove_punc(text)
    text = remove_numbers(text)
    text = remove_emoji(text)

    words = word_tokenize(text)

    cleaned = []
    for word in words:
        if word not in stop_words:
            cleaned.append(word)

    return ' '.join(cleaned)
