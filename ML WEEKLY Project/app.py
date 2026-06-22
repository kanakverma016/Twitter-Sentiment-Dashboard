from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Load dataset
df = pd.read_csv("Twitter_Data.csv")

# Dataset statistics
positive = len(df[df["category"] == 1])
neutral = len(df[df["category"] == 0])
negative = len(df[df["category"] == -1])
total = len(df)

@app.route("/")
def home():
    return render_template(
        "index.html",
        total=total,
        positive=positive,
        neutral=neutral,
        negative=negative
    )

@app.route("/predict", methods=["POST"])
def predict():

    tweet = request.form["tweet"]

    # Convert text into vector
    vector = vectorizer.transform([tweet])

    # Prediction
    prediction = model.predict(vector)[0]

    # Confidence score
    probabilities = model.predict_proba(vector)[0]
    confidence = round(max(probabilities) * 100, 2)

    # Sentiment label
    if prediction == 1:
        result = "Positive"

    elif prediction == 0:
        result = "Neutral"

    else:
        result = "Negative"

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        tweet=tweet,
        total=total,
        positive=positive,
        neutral=neutral,
        negative=negative
    )

if __name__ == "__main__":
    app.run(debug=True)