# Data Preparation Pipeline Project

## Goal
Build two data preparation pipelines using different datasets to practice data cleaning, feature engineering, and analytical question development. This project simulates a reusable workflow for future predictive modeling tasks.

This repository follows best practices by separating assignment analysis and reusable pipeline functions into separate files.

---

- **README.md** — assignment description and answers overview  
- **analysis.py** — answers questions 1–3 and runs pipelines  
- **pipelines.py** — reusable functions for data preparation  
- **data/** — contains datasets  

---

## Datasets Used

### College Completion Dataset
Used to analyze institutional and demographic factors associated with higher college completion rates.

### Job Placement Dataset
Used to examine what factors influence whether students obtain job placement after graduation.

---

## Step 1 — Problem Identification

### Job Placement Dataset
**Question:**  
What factors influence whether a student is successfully placed in a job?

**Business Metric:**  
Overall job placement rate (percentage of students placed)

---

### College Dataset
**Question:**  
What factors predict whether a college has a relatively high completion rate?

**Business Metric:**  
Percentage of colleges above the median completion rate

---

## Step 2 — Data Preparation
Each pipeline includes:

- Correcting variable types
- One-hot encoding categorical variables
- Scaling numeric variables
- Dropping unnecessary columns
- Creating target variable
- Calculating prevalence
- Splitting into train, tune, and test datasets

---

## Step 3 — Data Concerns

### Job Dataset
- Small dataset size  
- Possible class imbalance  
- Limited contextual variables  

### College Dataset
- Missing values in some features  
- High dimensionality after encoding  
- Completion threshold based on median may vary across datasets  

Both datasets can address the proposed questions but may require additional feature selection for future modeling.

---

## Step 4 — Pipeline Design
Reusable functions were created to:

1. Load and clean data  
2. Encode categorical variables  
3. Scale numeric variables  
4. Create target variable  
5. Split into train, tune, and test sets  

Pipelines are modular and reusable for future machine learning workflows.

---

## How to Run
```bash
python analysis.py