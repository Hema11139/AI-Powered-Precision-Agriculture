
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Dataset path
DATA_PATH = os.path.join(BASE_DIR, "data", "Crop_Recommendation.csv")

# Model save path
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print(data.head())

# Input features and target
X = data.drop("label", axis=1)
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train AI model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Check accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model trained successfully!")
print("Accuracy:", accuracy * 100, "%")

# Save model
MODEL_PATH = os.path.join(MODEL_DIR, "crop_model.pkl")
joblib.dump(model, MODEL_PATH)

print("Crop model saved successfully!")
