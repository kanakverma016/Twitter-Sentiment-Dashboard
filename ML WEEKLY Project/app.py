from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

TEXT_COLUMNS = ("clean_text", "text", "tweet", "tweet_text", "full_text", "content", "body", "Tweets")
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_CSV_ROWS = 5000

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

def sentiment_label(prediction):
    if prediction == 1:
        return "Positive"
    if prediction == 0:
        return "Neutral"
    return "Negative"

def first_existing_column(columns):
    normalized_columns = {str(column).strip().lower(): column for column in columns}
    for candidate in TEXT_COLUMNS:
        column = normalized_columns.get(candidate.lower())
        if column is not None:
            return column
    return None

def predict_texts(texts):
    vector = vectorizer.transform(texts)
    predictions = model.predict(vector)
    probabilities = model.predict_proba(vector)
    return [
        {
            "tweet": text,
            "prediction": sentiment_label(prediction),
            "confidence": round(max(probability) * 100, 2),
        }
        for text, prediction, probability in zip(texts, predictions, probabilities)
    ]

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

    result = sentiment_label(prediction)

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

@app.route("/predict-batch", methods=["POST"])
def predict_batch():
    if request.content_length and request.content_length > MAX_UPLOAD_BYTES:
        return render_template(
            "index.html",
            batch_error="CSV file is too large. Upload a file under 2 MB.",
            total=total,
            positive=positive,
            neutral=neutral,
            negative=negative
        )

    uploaded_file = request.files.get("csv_file")
    if uploaded_file is None or uploaded_file.filename == "":
        return render_template(
            "index.html",
            batch_error="Upload a CSV file first.",
            total=total,
            positive=positive,
            neutral=neutral,
            negative=negative
        )

    try:
        uploaded_data = pd.read_csv(uploaded_file, nrows=MAX_CSV_ROWS + 1)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
        return render_template(
            "index.html",
            batch_error="Could not read the CSV. Upload a valid UTF-8 CSV file.",
            total=total,
            positive=positive,
            neutral=neutral,
            negative=negative
        )

    if len(uploaded_data) > MAX_CSV_ROWS:
        return render_template(
            "index.html",
            batch_error="CSV row limit is 5000 rows. Upload a smaller file.",
            total=total,
            positive=positive,
            neutral=neutral,
            negative=negative
        )

    text_column = first_existing_column(uploaded_data.columns)
    if text_column is None:
        return render_template(
            "index.html",
            batch_error="CSV must include clean_text, text, tweet, tweet_text, full_text, content, body, or Tweets.",
            total=total,
            positive=positive,
            neutral=neutral,
            negative=negative
        )

    texts = uploaded_data[text_column].fillna("").astype(str).tolist()
    predictions = predict_texts(texts)

    return render_template(
        "index.html",
        batch_results=predictions[:25],
        batch_total=len(predictions),
        text_column=text_column,
        total=total,
        positive=positive,
        neutral=neutral,
        negative=negative
    )

if __name__ == "__main__":
    app.run(debug=True)
