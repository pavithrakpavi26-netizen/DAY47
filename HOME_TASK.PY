# Import libraries
import time
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Phase 1: Data Architecture

# Generate dataset
X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=10,
    n_redundant=5,
    weights=[0.9, 0.1],   # Imbalance
    random_state=42
)

# Split data (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling (IMPORTANT: fit only on train)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# Phase 2: Baseline Model

baseline_model = RandomForestClassifier(random_state=42)
baseline_model.fit(X_train_scaled, y_train)

y_pred = baseline_model.predict(X_test_scaled)

baseline_acc = accuracy_score(y_test, y_pred)
baseline_f1 = f1_score(y_test, y_pred)

print("Baseline Accuracy:", baseline_acc)
print("Baseline F1 Score:", baseline_f1)


# Grid Search (Accuracy)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5, 10]
}

grid_acc = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    scoring='accuracy',
    cv=5,
    n_jobs=-1
)

grid_acc.fit(X_train_scaled, y_train)

best_acc_model = grid_acc.best_estimator_

# Grid Search (F1 Score)

grid_f1 = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    scoring='f1',
    cv=5,
    n_jobs=-1
)

grid_f1.fit(X_train_scaled, y_train)

best_f1_model = grid_f1.best_estimator_

# Evaluate both
y_pred_acc = best_acc_model.predict(X_test_scaled)
y_pred_f1 = best_f1_model.predict(X_test_scaled)

print("\nGrid (Accuracy) → Accuracy:", accuracy_score(y_test, y_pred_acc),
      "F1:", f1_score(y_test, y_pred_acc))

print("Grid (F1) → Accuracy:", accuracy_score(y_test, y_pred_f1),
      "F1:", f1_score(y_test, y_pred_f1))

# Phase 3: Efficiency Warfare

# Exhaustive Grid Search Time
start = time.time()
grid_f1.fit(X_train_scaled, y_train)
grid_time = time.time() - start

# Randomized Search
param_dist = {
    'n_estimators': np.arange(10, 500),
    'max_depth': [None, 5, 10, 20, 30],
    'min_samples_split': [2, 5, 10, 15]
}

random_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_dist,
    n_iter=20,
    scoring='f1',
    cv=5,
    random_state=42,
    n_jobs=-1
)

start = time.time()
random_search.fit(X_train_scaled, y_train)
random_time = time.time() - start

# Evaluate Random Search
y_pred_rand = random_search.best_estimator_.predict(X_test_scaled)

rand_f1 = f1_score(y_test, y_pred_rand)

# Comparison Table
results = pd.DataFrame({
    'Method': ['GridSearch', 'RandomizedSearch'],
    'Time Taken (s)': [round(grid_time, 2), round(random_time, 2)],
    'Best F1 Score': [round(f1_score(y_test, best_f1_model.predict(X_test_scaled)), 3),
                      round(rand_f1, 3)]
})

print("\nComparison Table:")
print(results)