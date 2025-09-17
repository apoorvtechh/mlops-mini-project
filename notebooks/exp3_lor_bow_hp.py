# hyperparameter tuning

# Import necessary libraries
import mlflow
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import pandas as pd
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os
import pickle
import dagshub

# Initialize MLflow on DagsHub
mlflow.set_tracking_uri('https://dagshub.com/apoorvtechh/mlops-mini-project.mlflow')
dagshub.init(repo_owner='apoorvtechh', repo_name='mlops-mini-project', mlflow=True)


# ----------------- Load the data -----------------
df = pd.read_csv(
    'https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv'
).drop(columns=['tweet_id'])

# ----------------- Text Preprocessing -----------------
def lemmatization(text):
    lemmatizer = WordNetLemmatizer()
    return " ".join([lemmatizer.lemmatize(word) for word in text.split()])

def remove_stop_words(text):
    stop_words = set(stopwords.words("english"))
    return " ".join([word for word in str(text).split() if word not in stop_words])

def removing_numbers(text):
    return ''.join([char for char in text if not char.isdigit()])

def lower_case(text):
    return " ".join([word.lower() for word in text.split()])

def removing_punctuations(text):
    text = re.sub('[%s]' % re.escape(string.punctuation), ' ', text)
    return re.sub('\s+', ' ', text).strip()

def removing_urls(text):
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    return url_pattern.sub(r'', text)

def normalize_text(df):
    df['content'] = df['content'].apply(lower_case)
    df['content'] = df['content'].apply(remove_stop_words)
    df['content'] = df['content'].apply(removing_numbers)
    df['content'] = df['content'].apply(removing_punctuations)
    df['content'] = df['content'].apply(removing_urls)
    df['content'] = df['content'].apply(lemmatization)
    return df

# Apply preprocessing
df = normalize_text(df)

# Keep only happiness & sadness
df = df[df['sentiment'].isin(['happiness','sadness'])]
df['sentiment'] = df['sentiment'].replace({'sadness':0, 'happiness':1})

# Feature extraction
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['content'])
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------- Experiment Setup -----------------
mlflow.set_experiment("LoR Hyperparameter Tuning")

# Hyperparameter grid
param_grid = {
    'C': [0.1, 1, 10],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear']
}

# ----------------- Grid Search + Logging -----------------
with mlflow.start_run(run_name="LR GridSearch") as parent_run:
    
    grid_search = GridSearchCV(LogisticRegression(), param_grid, cv=5, scoring='f1', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    # Log each param combo as child run
    for params, mean_score, std_score in zip(
        grid_search.cv_results_['params'],
        grid_search.cv_results_['mean_test_score'],
        grid_search.cv_results_['std_test_score']
    ):
        with mlflow.start_run(run_name=f"LR with {params}", nested=True):
            model = LogisticRegression(**params)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)

            # Log params + metrics
            mlflow.log_params(params)
            mlflow.log_metric("mean_cv_score", mean_score)
            mlflow.log_metric("std_cv_score", std_score)
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)

            print(f"Params: {params}")
            print(f"Mean CV: {mean_score:.4f}, Std: {std_score:.4f}")
            print(f"Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")

    # ----------------- Best Model -----------------
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    mlflow.log_params(best_params)
    mlflow.log_metric("best_f1_score", best_score)

    print(f"\nBest Params: {best_params}")
    print(f"Best CV F1 Score: {best_score:.4f}")

    # Save best model + vectorizer as artifacts
    best_model = grid_search.best_estimator_

    with open("best_logreg.pkl", "wb") as f:
        pickle.dump(best_model, f)
    mlflow.log_artifact("best_logreg.pkl")

    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    mlflow.log_artifact("vectorizer.pkl")
