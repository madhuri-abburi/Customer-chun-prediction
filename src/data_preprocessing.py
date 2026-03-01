# src/data_preprocessing.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src.config import DATA_PATH


def preprocess_data():

    print("\n📦 Starting Data Preprocessing...\n")

    # Load dataset
    df = pd.read_csv(DATA_PATH)
    print("📂 Dataset loaded from:", DATA_PATH)
    print("Total Records:", len(df))
    print("Total Columns:", len(df.columns))

    # Drop ID if exists
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)
        print("✔ customerID column dropped")

    # Convert TotalCharges
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.fillna(df["TotalCharges"].median(), inplace=True)
        print("✔ TotalCharges cleaned and missing values handled")

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    print("\n📊 Target Distribution:")
    print(df["Churn"].value_counts())

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)
    print("✔ Categorical variables encoded")

    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    print("\nTotal Features after encoding:", X.shape[1])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n🔀 Train-Test Split:")
    print("Training Samples:", len(X_train))
    print("Testing Samples :", len(X_test))

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print("✔ Feature Scaling Applied")

    print("\n✅ Data Preprocessing Completed Successfully\n")

    return X_train, X_test, y_train, y_test, scaler, X.columns.tolist()


if __name__ == "__main__":
    preprocess_data()