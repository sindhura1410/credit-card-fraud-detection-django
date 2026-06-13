import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# ===============================
# 1. LOAD DATA
# ===============================
df = pd.read_csv("cleaned_creditcard_fraud_ml_version.csv")

print("Dataset Shape:", df.shape)

# OPTIONAL: reduce size if memory issue
df = df.sample(50000, random_state=42)

# ===============================
# 2. TARGET SPLIT
# ===============================
TARGET = "is_fraud"

X = df.drop([TARGET, "merchant", "job"], axis=1)
y = df[TARGET]

print("\nClass Distribution:")
print(y.value_counts())

# ===============================
# 3. CATEGORICAL HANDLING (ENCODER)
# ===============================
cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(exclude=["object"]).columns

encoder = OneHotEncoder(handle_unknown="ignore",sparse_output=False)

encoded = encoder.fit_transform(X[cat_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))

X = pd.concat([X[num_cols].reset_index(drop=True), encoded_df], axis=1)

print("\nAfter Encoding Shape:", X.shape)

# SAVE encoder + columns
joblib.dump(encoder, "encoder.pkl")
columns = X.columns.tolist()
joblib.dump(columns, "columns.pkl")

# ===============================
# 4. TRAIN TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# 5. SMOTE
# ===============================
smote = SMOTE(random_state=42, k_neighbors=1)
X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train).value_counts())

# ===============================
# 6. SCALING
# ===============================
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(scaler, "scaler.pkl")

# ===============================
# 7. MODEL
# ===============================
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# ===============================
# 8. EVALUATION
# ===============================
THRESHOLD = 0.7

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob > THRESHOLD).astype(int)

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ===============================
# 9. SAVE MODEL
# ===============================
joblib.dump(model, "fraud_model.pkl")

print("\n✅ Model, Encoder, Scaler, Columns saved!")
