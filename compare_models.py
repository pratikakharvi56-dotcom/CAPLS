import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from xgboost import XGBClassifier


# 1. Load dataset
df = pd.read_csv("CAPLS_Simplified_Dataset_with_Target.csv")

# 2. Select exactly 12 input features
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

# 3. Encode target labels
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# 4. Identify numerical and categorical columns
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

# 5. Preprocessing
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

# 6. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Seven ML algorithms
models = {

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "SVM": SVC(),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42
    ),

    "ANN": MLPClassifier(
        hidden_layer_sizes=(100, 50),
        max_iter=500,
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = {}
trained_models = {}

# 8. Train and evaluate all models
for name, classifier in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    results[name] = {
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Recall": recall * 100,
        "F1 Score": f1 * 100
    }

    trained_models[name] = pipeline

    print("\n================================")
    print(name)
    print("================================")

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        labels=range(len(encoder.classes_)),
        target_names=encoder.classes_,
        zero_division=0
    ))


# 9. Display comparison table
results_df = pd.DataFrame(results).T

print("\n========== SEVEN MODEL COMPARISON ==========")
print(results_df.round(2))

# 10. Select best algorithm based on accuracy
best_model_name = results_df["Accuracy"].idxmax()

best_model = trained_models[best_model_name]

print("\n================================")
print("BEST ALGORITHM:", best_model_name)
print("================================")

print(
    "Best Accuracy:",
    round(results_df.loc[best_model_name, "Accuracy"], 2),
    "%"
)

# 11. Save the best model for Flask
joblib.dump(best_model, "best_model.pkl")

# Save class label mapping
joblib.dump(
    encoder.classes_.tolist(),
    "class_labels.pkl"
)

print("\nBest model saved as best_model.pkl")
print("Class labels saved as class_labels.pkl")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")