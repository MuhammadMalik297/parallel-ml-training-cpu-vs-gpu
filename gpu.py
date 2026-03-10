import time
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

data = pd.read_csv("preprocessed_data.csv")

X = data.drop("target", axis=1)
y = data["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_results = []

start_time = time.time()
rf_model = XGBClassifier(
    booster='gbtree',
    tree_method='gpu_hist',
    n_estimators=100,
    max_depth=10,
    learning_rate=1,
    subsample=0.8,
    colsample_bynode=0.8,
    objective='binary:logistic',
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)
rf_predictions = rf_model.predict(X_test_scaled)
end_time = time.time()
rf_time = end_time - start_time
rf_accuracy = accuracy_score(y_test, rf_predictions)
model_results.append(("XGBoost - Random Forest Style", rf_time, rf_accuracy))

start_time = time.time()
gb_model = XGBClassifier(
    booster='gbtree',
    tree_method='gpu_hist',
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='binary:logistic',
    random_state=42
)
gb_model.fit(X_train_scaled, y_train)
gb_predictions = gb_model.predict(X_test_scaled)
end_time = time.time()
gb_time = end_time - start_time
gb_accuracy = accuracy_score(y_test, gb_predictions)
model_results.append(("XGBoost - Gradient Boosting", gb_time, gb_accuracy))

start_time = time.time()
linear_model = XGBClassifier(
    booster='gblinear',
    tree_method='gpu_hist',
    n_estimators=100,
    learning_rate=0.1,
    objective='binary:logistic',
    random_state=42
)
linear_model.fit(X_train_scaled, y_train)
linear_predictions = linear_model.predict(X_test_scaled)
end_time = time.time()
linear_time = end_time - start_time
linear_accuracy = accuracy_score(y_test, linear_predictions)
model_results.append(("XGBoost - Linear (SVM Style)", linear_time, linear_accuracy))

print("\n=== XGBoost Models with GPU Acceleration ===")
print("{:<35} {:<15} {:<10}".format("Model", "Training Time (s)", "Accuracy"))

for model_name, time_taken, accuracy in model_results:
    print("{:<35} {:<15.4f} {:<10.4f}".format(model_name, time_taken, accuracy))
