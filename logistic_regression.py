import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("CAPLS_Simplified_Dataset_with_Target.csv")

# Select 12 input features
features = [
    "subject",
    "previous_score",
    "attendance_rate",
    "study_time_minutes",
    "learning_style",
    "time_of_day",
    "internet_quality",
    "mood",
    "distractions",
    "difficulty_level",
    "content_type",
    "quiz_score"
]

X = df[features]
y = df["learning_outcome"]

# Encode target
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Identify columns
numeric_features = [
    "previous_score",
    "attendance_rate",
    "study_time_minutes",
    "distractions",
    "quiz_score"
]

categorical_features = [
    "subject",
    "learning_style",
    "time_of_day",
    "internet_quality",
    "mood",
    "difficulty_level",
    "content_type"
]

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Create Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
print("\nTraining Logistic Regression...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n================================")
print("LOGISTIC REGRESSION RESULTS")
print("================================")

print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("Precision:", round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2), "%")
print("Recall:", round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2), "%")
print("F1 Score:", round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2), "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# Save model separately
joblib.dump(model, "logistic_regression_model.pkl")
joblib.dump(label_encoder, "logistic_regression_labels.pkl")

print("\nLogistic Regression model saved successfully!")