"""
analysis.py

This file answers assignment questions 1–3 and executes
both data preparation pipelines.

It demonstrates:
- Business questions
- Metrics
- Running pipelines
- Prevalence calculations
- Data concerns

Heavily commented and follows PEP8 style.
"""

from pipelines import job_pipeline, college_pipeline


# =========================================================
# QUESTION 1 — BUSINESS QUESTIONS & METRICS
# =========================================================

# JOB DATASET QUESTION:
# What factors influence whether a student is placed in a job?

# BUSINESS METRIC:
# Job placement rate (proportion of students placed)


# COLLEGE DATASET QUESTION:
# What factors predict whether a college has a high completion rate?

# BUSINESS METRIC:
# Percentage of colleges above the median completion rate


# =========================================================
# RUN JOB PIPELINE
# =========================================================
print("\nRunning Job Placement Pipeline...\n")

job_train, job_tune, job_test = job_pipeline(
    "data/job_placement.csv"
)

print("Job dataset shapes:")
print("Train:", job_train.shape)
print("Tune:", job_tune.shape)
print("Test:", job_test.shape)

# Calculate prevalence of job placement
job_prevalence = job_train["target"].mean()
print("Job placement prevalence:", job_prevalence)


# =========================================================
# RUN COLLEGE PIPELINE
# =========================================================
print("\nRunning College Completion Pipeline...\n")

college_train, college_tune, college_test = college_pipeline(
    "data/colleges.csv",
    target_col="grad_150_value"
)

print("College dataset shapes:")
print("Train:", college_train.shape)
print("Tune:", college_tune.shape)
print("Test:", college_test.shape)

# Calculate prevalence of high completion colleges
college_prevalence = college_train["target"].mean()
print("College completion prevalence:", college_prevalence)


# =========================================================
# QUESTION 3 — DATA CONCERNS / INSTINCTS
# =========================================================
print("\nData Concerns & Observations:")
print("- Job dataset is relatively small and may limit generalization.")
print("- Some variables required cleaning and type conversion.")
print("- College dataset contains many features and missing values.")
print("- One-hot encoding increases dimensionality.")
print("- Median threshold chosen for target is data-dependent.")