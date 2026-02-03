from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
import joblib
import os

def train_models(X_train, y_train):
    os.makedirs("models", exist_ok=True)

    # ✅ Tuned Logistic Regression
    lr = LogisticRegression(
        max_iter=2000,
        C=1.5,
        solver="liblinear"
    )
    lr.fit(X_train, y_train)

    # ✅ Tuned Decision Tree
    dt = DecisionTreeClassifier(
        max_depth=6,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    dt.fit(X_train, y_train)

    # Save models
    joblib.dump(lr, "models/logistic_model.pkl")
    joblib.dump(dt, "models/decision_tree_model.pkl")

    return lr, dt
