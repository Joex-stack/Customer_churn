from sklearn.pipeline import Pipeline
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.metrics import precision_recall_curve, classification_report, confusion_matrix
import numpy as np

import matplotlib.pyplot as plt

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv").drop_duplicates().drop(columns=['customerID'])

df.columns = df.columns.str.lower().str.replace(' ', '_')

# Convert 'totalcharges' to numeric, coercing errors
df['totalcharges'] = pd.to_numeric(df['totalcharges'], errors='coerce')
df['partner'] = df['partner'].astype('object')
# Split dataset into train and test sets
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
df_train.reset_index(drop=True, inplace=True)
df_test.reset_index(drop=True, inplace=True)

imputer = SimpleImputer(strategy="median")
df_train['totalcharges'] = imputer.fit_transform(df_train[['totalcharges']])
df_test['totalcharges'] = imputer.transform(df_test[['totalcharges']])

X_train = df_train.drop(columns=['churn'])
X_test = df_test.drop(columns=['churn'])



y_train_enc = df_train['churn'].map({'Yes': 1, 'No': 0})
y_test_enc = df_test['churn'].map({'Yes': 1, 'No': 0})

# Column lists
categorical = [
    'gender', 'seniorcitizen', 'partner', 'dependents', 'phoneservice',
    'multiplelines', 'internetservice', 'onlinesecurity', 'onlinebackup',
    'deviceprotection', 'techsupport', 'streamingtv', 'streamingmovies',
    'contract', 'paperlessbilling', 'paymentmethod'
]
numerical = ['tenure', 'monthlycharges', 'totalcharges']

# Column transformer = your preprocess steps
preprocessor = make_column_transformer(
    (Pipeline([
        ('imputer', SimpleImputer(strategy="median")),
        ('scaler', StandardScaler())
    ]), numerical),

    (OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"), categorical),

    remainder="passthrough",
    verbose_feature_names_out=False
)

# SVM model
svm_model = SVC(
    kernel='rbf',
    C=1,
    gamma='auto',
    probability=True,
    class_weight={0: 2, 1: 20},
    random_state=42
)

# Full pipeline (preprocess + model)
pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', svm_model)
])

# Fit model
pipeline.fit(X_train, y_train_enc)

# Predict probabilities
y_prob = pipeline.predict_proba(X_test)[:, 1]

# Find best threshold for F1
precisions, recalls, thresholds = precision_recall_curve(y_test_enc, y_prob)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"Best threshold: {best_threshold:.3f}")
print(f"Precision: {precisions[best_idx]:.3f}")
print(f"Recall: {recalls[best_idx]:.3f}")
print(f"F1: {f1_scores[best_idx]:.3f}")

# Predict with tuned threshold
y_pred = (y_prob >= best_threshold).astype(int)
print(classification_report(y_test_enc, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test_enc, y_pred)


joblib.dump(pipeline, "svm_churn_pipeline.joblib")
joblib.dump(best_threshold, "svm_best_threshold.joblib")
print("Model and threshold saved.")
