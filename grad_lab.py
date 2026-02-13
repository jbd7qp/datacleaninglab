import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from pipelines import job_pipeline, college_pipeline

# Generic kNN functions
def train_and_evaluate_knn(X_train, X_test, y_train, y_test, k=3, threshold=0.5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)

    # Predict probabilities
    probs = model.predict_proba(X_test)[:, 1]

    # Apply threshold
    preds = (probs >= threshold).astype(int)

    # Results dataframe
    results = pd.DataFrame({
        "actual": y_test.values,
        "predicted": preds,
        "probability_positive": probs
    })

    # Confusion matrix and accuracy
    cm = confusion_matrix(y_test, preds)
    acc = accuracy_score(y_test, preds)

    print(f"\nResults for k={k}, threshold={threshold}")
    print("Confusion Matrix:\n", cm)
    print("Accuracy:", acc)

    return results, cm, acc

def optimize_knn(X_train, X_test, y_train, y_test, k_values=[1,3,5], thresholds=[0.4,0.5,0.6]):
    summary = []
    for k in k_values:
        for thresh in thresholds:
            _, _, acc = train_and_evaluate_knn(X_train, X_test, y_train, y_test, k=k, threshold=thresh)
            summary.append({"k": k, "threshold": thresh, "accuracy": acc})
    summary_df = pd.DataFrame(summary)
    return summary_df

# Load and prepare datasets
job_train, job_tune, job_test = job_pipeline("data/job_placement.csv")
college_train, college_tune, college_test = college_pipeline(
    "data/colleges.csv",
    target_col="grad_150_value"
)

def split_features_targets(df):
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y

X_train_job, y_train_job = split_features_targets(job_train)
X_test_job, y_test_job = split_features_targets(job_test)

X_train_col, y_train_col = split_features_targets(college_train)
X_test_col, y_test_col = split_features_targets(college_test)

# Scale features
scaler_job = StandardScaler()
X_train_job_scaled = scaler_job.fit_transform(X_train_job)
X_test_job_scaled = scaler_job.transform(X_test_job)

scaler_col = StandardScaler()
X_train_col_scaled = scaler_col.fit_transform(X_train_col)
X_test_col_scaled = scaler_col.transform(X_test_col)

# Train and evaluate kNN models
print("Job Placement kNN Results")
results_job, cm_job, acc_job = train_and_evaluate_knn(
    X_train_job_scaled, X_test_job_scaled, y_train_job, y_test_job, k=3, threshold=0.5
)

print("\nCollege Completion kNN Results")
results_col, cm_col, acc_col = train_and_evaluate_knn(
    X_train_col_scaled, X_test_col_scaled, y_train_col, y_test_col, k=3, threshold=0.5
)

# Question 3: Display sample results
print("\nSample kNN Results — Job Placement")
print(results_job.head(10))

print("\nSample kNN Results — College Completion")
print(results_col.head(10))

# Optimize k and threshold
print("\nOptimizing Job Placement kNN")
summary_job = optimize_knn(
    X_train_job_scaled, X_test_job_scaled, y_train_job, y_test_job,
    k_values=[1,3,5,7], thresholds=[0.4,0.5,0.6]
)
print(summary_job)

print("\nOptimizing College Completion kNN")
summary_col = optimize_knn(
    X_train_col_scaled, X_test_col_scaled, y_train_col, y_test_col,
    k_values=[1,3,5,7], thresholds=[0.4,0.5,0.6]
)
print(summary_col)

# Question 4
# Changing k affects predicted probabilities because neighbors change.
# The same threshold may produce different predictions with different k.
# Confusion matrix will not remain the same at the same threshold.

# Question 5
# False positives indicate overestimating positives.
# False negatives indicate missing positives.
# Model concerns: sensitivity to scaling, high dimensionality, one-hot encoding adds noise.
# Positive: can detect patterns if features are relevant and balanced.

# Question 6
# Functions created above handle cleaning/splitting (pipelines) and training/testing kNN.
# They allow testing different k and threshold values.

# Question 7
# Performance varies with k and threshold.
# Lower thresholds increase recall, higher thresholds increase precision.
# Moderate k balances bias and variance.
# Adjusting k and threshold helps fine-tune performance.

# Question 8
# Choose another target variable (e.g., grad_100_value or placement_rate).
# Same pipelines and functions can be reused.
# Demonstrates modular, reusable workflow for multiple questions.