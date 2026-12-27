# Text Emotion Detection

A machine learning-based NLP project that predicts the emotion expressed in a given text.

The model classifies text into six emotion categories:
- Sadness
- Anger
- Love
- Surprise
- Fear
- Joy

The project uses text preprocessing, TF-IDF feature extraction, and machine learning algorithms to identify emotions. A Streamlit application allows users to enter text and get predictions.

## Technologies Used
- **Python** – Main programming language
- **Pandas & NumPy** – Data handling and manipulation
- **NLTK** – Text preprocessing and tokenization
- **Scikit-learn** – Feature extraction, model training and evaluation
- **Matplotlib & Seaborn** – Data visualization
- **Joblib** – Saving and loading the trained model
- **Streamlit** – Building the interactive web application

## Model Development
The following steps were performed during model development:

1. Loaded and explored the emotion dataset.
2. Cleaned the text by converting it to lowercase, removing unnecessary characters, tokenizing, and removing stopwords.
3. Split the dataset into training and testing sets using an 80:20 ratio.
4. Applied Bag of Words and TF-IDF for text feature extraction.
5. Experimented with different machine learning algorithms:
   - Multinomial Naive Bayes
   - Logistic Regression
   - Support Vector Classifier (SVC)
   - Linear Support Vector Classification (LinearSVC)
6. Used GridSearchCV to tune the hyperparameter of the selected model.
7. Evaluated the final model using accuracy, precision, recall, F1-score, and a confusion matrix.

## Model Performance
The final model uses **TF-IDF with bigrams and LinearSVC**, with the hyperparameter tuned using GridSearchCV.

| Metric | Score |
|---|---:|
| Test Accuracy | 90.13% |
| Macro F1-score | 0.87 |
| Weighted F1-score | 0.90 |

The best hyperparameter was `C = 10`, selected using macro F1-score as the GridSearchCV scoring metric.

## How to Run the Project
### 1. Clone the repository

```bash
git clone https://github.com/uditdev101/Emotion_Detection.git
cd Emotion_Detection
```

### 2. Create a virtual environment

```bash
python -m venv venv
```
Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```
The application will open in the browser, where you can enter text and get an emotion prediction.

## Project Structure
```text
Emotion_Detection/
│
├── models/
│   └── emotion_model.pkl
│
├── notebooks/
│   └── emotion_detection.ipynb
│
├── app.py
├── preprocessing.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Live Demo

Try the application here: [Text Emotion Detection](https://emotiondetection-tpvaxpxnbzwjffvepajsd6.streamlit.app/)