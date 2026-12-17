# Customer Churn Predictor (Team 25 · Binary Brains)

Intro to ML final project. A Streamlit web app that predicts whether a telecom
customer will **leave (churn)** or **stay**.

What the app does:
- **Predict:** 12 inputs → prediction, the vote of the 5 most similar customers,
  "what if" changes, and the real answer for test customers.
- **Batch scoring:** upload a file, get predictions sorted by risk, download them.
- **Model performance:** F1, precision, recall, accuracy and the confusion matrix,
  calculated in the app with the saved model on the 570 test customers.
- **How it works:** the Pipeline, the new features and the limitations.

**Live app:** _paste the Streamlit link here after deploying_

## Model

- Data: [Iranian Churn Dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)
  (UCI Machine Learning Repository, CC BY 4.0). 3,150 rows, 2,850 after removing duplicates.
- Model: K-Nearest Neighbours, k = 5, saved as one scikit-learn Pipeline:
  feature engineering → StandardScaler (9 number features) → KNN.
- Split: 80% train / 20% test, `random_state=42`, stratified (same as our notebook).
- Test set (570 customers): F1 0.800, precision 0.840, recall 0.764, accuracy 0.940.
  5-fold CV F1 on the training set: 0.809 ± 0.020.

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit app. It only loads the saved model, it does not train. |
| `model.joblib` | The trained Pipeline (saved with scikit-learn 1.9.1). |
| `churn_features.py` | Feature engineering used inside the Pipeline (needed to load the model). |
| `train_data.csv` | The 2,280 training rows, used to show the 5 most similar customers. |
| `test_data.csv` | The 570 test rows: examples, random test customer and the performance tab. |
| `train_model.py` | Trains the Pipeline once and saves `model.joblib`, `train_data.csv` and `test_data.csv`. |
| `Customer Churn.csv` | The dataset. |
| `requirements.txt` | Library versions (the same versions used to save the model). |
| `.streamlit/config.toml` | The app theme: colors, fonts, layout settings. |
| `static/` | The Geist font files used by the theme (SIL Open Font License). |

## Run on your laptop

```
pip install -r requirements.txt
streamlit run app.py
```

Python 3.12 or newer. On Windows you can also double-click `run_app_windows.bat`.

To train the model again: `python train_model.py`.
