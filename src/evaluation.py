import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, classification_report

from src.data_preprocessing import preprocess_data
from src.config import MODEL_PATH, CONF_MATRIX_PATH, FEATURE_IMPORTANCE_PATH

def evaluate():

    print("\n📊 Starting Model Evaluation...\n")

    X_train, X_test, y_train, y_test, _, feature_names = preprocess_data()

    model = joblib.load(MODEL_PATH)

    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"✅ Accuracy: {round(acc*100,2)} %\n")

    print("📄 Classification Report:\n")
    print(classification_report(y_test, y_pred))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix")
    plt.savefig(CONF_MATRIX_PATH)
    plt.close()

    # Feature Importance
    if hasattr(model, "feature_importances_"):
        importances = pd.Series(model.feature_importances_, index=feature_names)
        importances.sort_values().tail(10).plot(kind="barh")
        plt.title("Top 10 Important Features")
        plt.savefig(FEATURE_IMPORTANCE_PATH)
        plt.close()

    print("\n🎉 Evaluation Completed Successfully!\n")

if __name__ == "__main__":
    evaluate()