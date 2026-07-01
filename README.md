# Twitter Sentiment Dashboard

Flask dashboard for classifying tweet sentiment with a TF-IDF vectorizer and Logistic Regression model.

## Run Locally

```bash
cd "ML WEEKLY Project"
python app.py
```

Open the local Flask URL shown in the terminal.

## Analyze a Tweet

Use the **Analyze Tweet** form to classify one text input and view the model confidence score.

## Analyze a CSV

Use the **Analyze Tweet CSV** form to classify many rows at once. The uploaded file must include one tweet text column named `clean_text`, `text`, `tweet`, `tweet_text`, `full_text`, `content`, `body`, or `Tweets`.

Uploads are limited to 2 MB and 5000 rows. The page shows the first 25 predictions with confidence scores.
