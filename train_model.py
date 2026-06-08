import pandas as pd

data = pd.read_csv("dataset.csv")

X = data[
    [
        "attendance",
        "study_hours",
        "assignment_marks"
    ]
]

y = data["final_score"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Rows:", len(X_train))
print("Testing Rows:", len(X_test))
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

print("Model Trained Successfully")
predictions = model.predict(X_test)

print("Predictions:")
print(predictions)

print("Actual Scores:")
print(y_test.values)
from sklearn.metrics import r2_score

accuracy = r2_score(y_test, predictions)

print("Accuracy:", accuracy)
import joblib

joblib.dump(model, "student_model.pkl")

print("Model Saved Successfully")