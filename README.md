# Medical Insurance Cost Analysis

A Python data analysis project that explores what drives individual medical insurance charges and builds regression models to predict them.

## Key result

Smoking status is by far the strongest driver of charges. The best model, a Ridge regression on degree-2 polynomial features, explains about **78% of the variation in charges on held-out test data** (R² = 0.784).

## Objectives

- Load the data into a pandas DataFrame and clean it, including the blank entries.
- Visualize the features and run exploratory data analysis to find the attributes with the most effect on charges.
- Build single-variable and multiple-variable linear regression models to predict charges.
- Use Ridge regression and polynomial features to refine the performance of the models.

## Dataset

File: `data/medical_insurance_dataset.csv` (2,772 rows, 7 columns, no header row).

| Column | Description | Type |
|---|---|---|
| `age` | Age in years | integer |
| `gender` | Gender, coded 1 or 2 | integer |
| `bmi` | Body mass index | float |
| `no_of_children` | Number of children | integer |
| `smoker` | Smoker status, coded 0 (non-smoker) or 1 (smoker) | integer |
| `region` | US region: 1 = NW, 2 = NE, 3 = SW, 4 = SE | integer |
| `charges` | Annual insurance charges (target) | float |

Source: Source: “medical_insurance_dataset.csv”, provided in the course “Data Analysis with Python” by IBM on Coursera, and used here for learning purposes.

## Data cleaning

- Replaced `?` placeholders with missing values.
- Filled the 7 missing `smoker` values with the most frequent value, and the 4 missing `age` values with the mean age.
- Converted `age` and `smoker` to integers.
- Rounded `bmi` and `charges` to 2 decimals.

## Exploratory analysis

- **Correlation with charges:** smoker 0.79, age 0.30, bmi 0.20. Children (0.07), gender (0.06) and region (0.05) are close to zero.
- **BMI vs charges:** a weak positive trend, with the points split into two clusters of charges.
- **Smoker vs charges:** the box plot explains the clusters. Smokers' median charge is roughly five times the non-smokers' median, and their charges vary much more.
- Charges are right-skewed: most people pay under about 15,000, with a smaller group between about 30,000 and 50,000.

## Models and results

| Model | Features | R² | Scored on |
|---|---|---|---|
| Single-variable linear regression | smoker | 0.622 | all data |
| Multiple linear regression | all six | 0.750 | all data |
| Pipeline: scaling, degree-2 polynomial features, linear regression | all six | 0.845 | all data |
| Ridge regression (alpha = 0.1) | all six | 0.676 | test set (20%, 555 rows) |
| Ridge on degree-2 polynomial features (alpha = 0.1) | all six | **0.784** | test set (20%, 555 rows) |

The first three scores are measured on the same data the models were trained on, so they look better than they would on new people. The fair comparison is between the two Ridge models, which are scored on rows the models never saw: adding polynomial features raises the test R² from 0.676 to 0.784.

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open `Insurance_Cost_Analysis.ipynb` and choose **Kernel, Restart and Run All**. The notebook reads the data from `data/medical_insurance_dataset.csv`, so keep the `data` folder next to the notebook:

```
medical-insurance-charges-analysis/
    Insurance_Cost_Analysis.ipynb
    README.md
    data/
        medical_insurance_dataset.csv
```

## Limitations and next steps

- The Ridge `alpha` (0.1) was chosen by hand. Grid Search with cross-validation would choose it more reliably, and would also help choose the polynomial degree.
- Results come from a single train/test split. Cross-validation would give a steadier estimate.
- Duplicate rows were not checked. Duplicates in both the training and test sets can make the test score look better than it is.
- `region` is coded 1 to 4 but has no real order. One-hot encoding would be a better way to include it.
- About 22% of the variation in charges is still unexplained, so the model cannot predict an individual's charge exactly.

## Tools

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter