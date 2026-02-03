from data_preprocessing import preprocess_data
from model_training import train_models
from model_evaluation import evaluate_model

# Load and preprocess data
X_train, X_test, y_train, y_test = preprocess_data(
    "dataset/Telco-Customer-Churn.csv"
)

# Train models
lr_model, dt_model = train_models(X_train, y_train)

# Evaluate models
evaluate_model(lr_model, X_test, y_test, "Logistic_Regression")
evaluate_model(dt_model, X_test, y_test, "Decision_Tree")
