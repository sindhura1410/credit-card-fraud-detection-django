from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# ===============================
# LOAD ALL FILES
# ===============================
model = joblib.load("fraud_model.pkl")
scaler = joblib.load("scaler.pkl")
encoder = joblib.load("encoder.pkl")
columns = joblib.load("columns.pkl")

THRESHOLD = 0.7

# ===============================
# HOME
# ===============================
@app.route("/")
def home():
    return render_template("index.html")

# ===============================
# PREDICT
# ===============================
@app.route("/predict", methods=["POST"])
def predict():

    data = request.form.to_dict()

    # Convert numeric
    for key in data:
        try:
            data[key] = float(data[key])
        except:
            pass

    input_df = pd.DataFrame([data])

    # 🔥 DROP unused columns (same as training)
    input_df = input_df.drop(["merchant", "job"], axis=1, errors="ignore")

    # Split categorical & numerical
    cat_cols = input_df.select_dtypes(include=["object"]).columns
    num_cols = input_df.select_dtypes(exclude=["object"]).columns

    # Encode categorical
    encoded = encoder.transform(input_df[cat_cols])
    encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(cat_cols))

    # Combine
    input_df = pd.concat([input_df[num_cols].reset_index(drop=True), encoded_df], axis=1)

    # Match training columns
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Scale
    scaled = scaler.transform(input_df)

    # Predict
    prob = model.predict_proba(scaled)[0][1]
    prediction = 1 if prob > THRESHOLD else 0

    fraud_percent = round(prob * 100, 2)
    safe_percent = round((1 - prob) * 100, 2)

    if prediction == 1:
        return render_template(
            "index.html",
            prediction_text="⚠ Fraud Transaction",
            probability=fraud_percent,
            is_fraud=True
        )
    else:
        return render_template(
            "index.html",
            prediction_text="✓ Genuine Transaction",
            probability=safe_percent,
            is_fraud=False
        )

# ===============================
# RUN
# ===============================
if __name__ == "__main__":
    app.run(debug=True)