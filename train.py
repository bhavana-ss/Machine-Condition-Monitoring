"""Create sample sensor data, train the model and save it."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

FEATURES = ["temperature", "vibration", "speed", "current"]


def make_data(n=2000, seed=42):
    # Sample data, not real machine readings
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "temperature": rng.normal(70, 10, n),
        "vibration": rng.normal(5, 1.5, n),
        "speed": rng.normal(1500, 100, n),
        "current": rng.normal(10, 2, n),
    })
    df["fault"] = ((df.temperature > 80) | (df.vibration > 6.5) | (df.current > 13)).astype(int)
    return df


def train():
    df = make_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["fault"], test_size=0.2, random_state=42, stratify=df["fault"])
    model = RandomForestClassifier(random_state=42).fit(X_train, y_train)
    pred = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, pred))
    print(classification_report(y_test, pred))
    joblib.dump(model, "model.pkl")
    return model


if __name__ == "__main__":
    train()
