import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "Tele-customer-churn.csv")

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(MODEL_DIR, "churn_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURE_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")

METRICS_PATH = os.path.join(OUTPUT_DIR, "model_metrics.csv")
CONF_MATRIX_PATH = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
FEATURE_IMPORTANCE_PATH = os.path.join(OUTPUT_DIR, "feature_importance.png")
PREDICTIONS_PATH = os.path.join(OUTPUT_DIR, "predictions.csv")
