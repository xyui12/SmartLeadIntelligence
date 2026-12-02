
import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import LEAD_CATEGORIES


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "sample_leads.csv"
)


class LeadClassifier:

    def __init__(self):
        self.model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True
                )
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced"
                )
            )
        ])

        self.is_trained = False

    def train(self):

        if not os.path.exists(DATA_PATH):
            raise FileNotFoundError(
                "Training dataset not found."
            )

        df = pd.read_csv(DATA_PATH)

        df = df.dropna(
            subset=["inquiry", "service_category"]
        )

        df["inquiry"] = df["inquiry"].astype(str)
        df["service_category"] = (
            df["service_category"].astype(str)
        )

        if len(df) < 10:
            raise ValueError(
                "Not enough training examples."
            )

        self.model.fit(
            df["inquiry"],
            df["service_category"]
        )

        self.is_trained = True

        return len(df)

    def predict(self, inquiry):

        if not self.is_trained:
            self.train()

        if not inquiry.strip():
            raise ValueError(
                "Please enter a customer inquiry."
            )

        probabilities = self.model.predict_proba(
            [inquiry]
        )[0]

        predicted_index = probabilities.argmax()

        category = self.model.classes_[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index]
        )

        return {
            "category": category,
            "confidence": round(confidence * 100, 2)
        }


def get_classifier():

    classifier = LeadClassifier()
    classifier.train()

    return classifier
