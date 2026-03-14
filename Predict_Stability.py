# ============================================================
# AI-Driven Predictive Maintenance (Regression Version)
# Predict Numerical Stability Index (stab)
# ============================================================

import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

MODEL_FILE = "smart_grid_regression_model.pkl"
SCALER_FILE = "scaler.pkl"

# ============================================================
# 1. Load Dataset
# ============================================================

df = pd.read_csv("Data_for_UCI_named.csv")

# Features (exclude stab and stabf)
X = df.drop(["stab", "stabf"], axis=1)

# Target = continuous stability index
y = df["stab"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# 2. Train OR Load Model
# ============================================================

if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
    print("\nLoading existing regression model...")
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
else:
    print("\nTraining regression model...")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
   
    #model = RandomForestRegressor(
    #    n_estimators=300,
    #    random_state=42
    #)
    
    model = XGBRegressor(
    n_estimators=5500,
    learning_rate=0.025,
    max_depth=7,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1,
    objective="reg:squarederror",
    random_state=42
)

    model.fit(X_train_scaled, y_train)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)

    print("Regression model trained and saved.")

# ============================================================
# 3. Evaluate Regression Model
# ============================================================

X_test_scaled = scaler.transform(X_test)
y_pred = model.predict(X_test_scaled)

print("\n================ REGRESSION PERFORMANCE ================")
print("R² Score:", round(r2_score(y_test, y_pred), 4))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 4))

# ============================================================
# 4. Prediction + Stability Decision
# ============================================================

def predict_grid_stability(input_data, alert_margin=0.05):
    """
    Predict stability index and maintenance alert.
    
    alert_margin: safety buffer near zero for early warning
    """

    feature_names = X.columns
    input_df = pd.DataFrame([input_data], columns=feature_names)

    input_scaled = scaler.transform(input_df)
    predicted_stab = model.predict(input_scaled)[0]

    # Classification logic
    if predicted_stab > alert_margin:
        status = "⚠ UNSTABLE – Immediate Maintenance Required"
    elif predicted_stab > 0:
        status = "⚠ Borderline Instability – Preventive Check Recommended"
    else:
        status = "✅ Stable Operation"

    print("\n---------------- PREDICTION RESULT ----------------")
    print("Predicted Stability Index:", round(predicted_stab, 5))
    print("System Status:", status)

    return predicted_stab, status


# ============================================================
# 5. Example Simulated IoT Input
# ============================================================

sample_input = [
    3.11444157316459,4.7810719488806,2.42791805937691,7.98950897578422,2.67315578994365,-0.918191453302326,-0.652736046215123,-1.1022282904262,0.867949883663463,0.888858481934323,0.460586643612012,0.965025952011073
]

predict_grid_stability(sample_input)

print("\nSystem ready for real-time stability index prediction.")