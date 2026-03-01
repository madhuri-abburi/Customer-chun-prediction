# src/train.py

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier

from src.data_preprocessing import preprocess_data
from src.config import (
    MODEL_DIR, MODEL_PATH, SCALER_PATH,
    FEATURE_PATH, METRICS_PATH,
    CONF_MATRIX_PATH, FEATURE_IMPORTANCE_PATH
)

os.makedirs(MODEL_DIR, exist_ok=True)

def train_models():

    print("\n🚀 Starting Model Training...\n")

    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_data()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
    }

    results = []

    for name, model in models.items():

        print(f"🔹 Training {name}...")

        cv_score = cross_val_score(model, X_train, y_train, cv=5, scoring="f1").mean()

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob)

        print(f"   Accuracy : {acc:.4f}")
        print(f"   Precision: {prec:.4f}")
        print(f"   Recall   : {rec:.4f}")
        print(f"   F1 Score : {f1:.4f}")
        print(f"   ROC-AUC  : {roc:.4f}")
        print(f"   CV F1    : {cv_score:.4f}\n")

        results.append({
            "Model": name,
            "CV F1-score": cv_score,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1,
            "ROC-AUC": roc
        })

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print("   Confusion Matrix:")
        print(cm)
        print("-" * 50)

        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title(f"{name} Confusion Matrix")
        plt.savefig(CONF_MATRIX_PATH)
        plt.close()

        # Feature Importance
        if hasattr(model, "feature_importances_"):
            importance = model.feature_importances_
            feat_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            }).sort_values("Importance", ascending=False)

            print("\n   Top 5 Important Features:")
            print(feat_df.head(5))
            print("-" * 50)

            plt.figure(figsize=(8,6))
            sns.barplot(x="Importance", y="Feature", data=feat_df.head(15))
            plt.tight_layout()
            plt.savefig(FEATURE_IMPORTANCE_PATH)
            plt.close()

    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_PATH, index=False)

    best_model_name = results_df.sort_values("F1-score", ascending=False).iloc[0]["Model"]
    best_model = models[best_model_name]

    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(feature_names, FEATURE_PATH)

    print("\n✅ Training Complete")
    print("🏆 Best Model:", best_model_name)
    print("📁 Metrics saved to:", METRICS_PATH)


if __name__ == "__main__":
    train_models()