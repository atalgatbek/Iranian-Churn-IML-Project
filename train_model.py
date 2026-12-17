"""Train our best model once and save it to model.joblib.

Run:  python train_model.py
The app (app.py) only LOADS model.joblib. It never trains the model again.

Same data steps and split as our Week 3 notebook:
drop duplicates -> 80/20 split (random_state=42, stratify) -> features ->
StandardScaler on 9 number features (fit on train only) -> KNN with k = 5.
"""
import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from churn_features import NUM_FEATURES, RAW_COLUMNS, keep_feature_order, make_features

# 1. Load and clean (as in the notebook)
df = pd.read_csv("Customer Churn.csv")
df.columns = df.columns.str.replace("  ", " ")
df = df.drop_duplicates()                      # 3,150 -> 2,850 rows
X = df[RAW_COLUMNS]                            # raw inputs (Age is dropped)
y = df["Churn"]

# 2. Same split as the notebook
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Pipeline: features -> scaling -> same column order -> KNN
scaling = ColumnTransformer([("scaling", StandardScaler(), NUM_FEATURES)],
                            remainder="passthrough", verbose_feature_names_out=False)
scaling.set_output(transform="pandas")          # keep column names after scaling

model = Pipeline([
    ("features", FunctionTransformer(make_features)),
    ("scaling", scaling),
    ("order", FunctionTransformer(keep_feature_order)),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])
model.fit(X_train, y_train)

# 4. Check: the numbers must match our report (KNN test F1 = 0.800)
pred = model.predict(X_test)
print("scikit-learn", sklearn.__version__)
print(f"train {len(X_train)} rows, test {len(X_test)} rows, test churners {int(y_test.sum())}")
print(f"Test  F1 {f1_score(y_test, pred):.4f}  Precision {precision_score(y_test, pred):.4f}  "
      f"Recall {recall_score(y_test, pred):.4f}  Accuracy {accuracy_score(y_test, pred):.4f}")
print("Confusion matrix [[TN FP] [FN TP]]:", confusion_matrix(y_test, pred).tolist())
cv = cross_val_score(model, X_train, y_train, cv=5, scoring="f1")
print(f"5-fold CV F1 {cv.mean():.4f} +/- {cv.std():.4f}")

# 5. Save the trained model + the rows the app needs
#    train_data.csv: the app shows the 5 nearest training customers
#    test_data.csv:  the app checks the model on these 570 unseen customers
joblib.dump(model, "model.joblib")
for name, X_part, y_part in [("train_data.csv", X_train, y_train), ("test_data.csv", X_test, y_test)]:
    rows = X_part.copy()
    rows["Churn"] = y_part
    rows.index.name = "Row"
    rows.to_csv(name)
print("Saved model.joblib, train_data.csv and test_data.csv")
