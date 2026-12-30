# InternNet AI/ML Developer Internship

Three end-to-end machine learning projects I built during my AI/ML Developer Internship at **InternNet**. Each one goes from raw data to a saved model that can make predictions on new inputs.

| # | Project | Problem type | Final model | Headline result |
|:-:|---|---|---|---|
| 1 | [House Price Prediction](House%20Price%20Prediction%20Model/) | Regression | XGBoost | R² 0.843, average error about $29,600 |
| 2 | [Iris Flower Classification](Iris%20Flower%20Classification%20Model/) | Multiclass classification | Decision Tree | 93.3% validation accuracy (28 of 30) |
| 3 | [Diabetes Prediction](Diabetes%20Prediction%20Model/) | Binary classification, imbalanced | XGBoost | 81.5% recall, 75.3% accuracy |

Each project folder has its own README with more detail.

## Projects

### 1. House Price Prediction

**Goal:** estimate the median house value of a California district from its attributes.

- **Data:** scikit-learn's California Housing dataset (20,640 rows, 8 features), split 80/20.
- **Approach:** explored the data, set a linear baseline, then moved to tree ensembles. I engineered three features: distance to San Francisco, bedrooms per room and income per occupant.

| Model | MAE ($100k) | RMSE ($100k) | R² |
|---|:-:|:-:|:-:|
| Linear Regression | 0.5332 | 0.7456 | 0.576 |
| Random Forest | 0.3275 | 0.5053 | 0.805 |
| Random Forest + engineered features | 0.3032 | 0.4807 | 0.824 |
| Tuned Random Forest | 0.3038 | 0.4786 | 0.825 |
| **XGBoost + engineered features** | **0.2956** | **0.4537** | **0.843** |

**Takeaway:** moving from a linear model to a Random Forest gave the biggest improvement. Feature engineering and boosting added smaller gains on top.

### 2. Iris Flower Classification

**Goal:** identify an iris as *setosa*, *versicolor* or *virginica* from four measurements.

- **Data:** scikit-learn's Iris dataset (150 flowers, 50 per species), with a stratified 80/20 split.
- **Approach:** compared three classifiers, checked them with 5-fold cross-validation, then tuned the Decision Tree with `GridSearchCV`.

| Model | Validation accuracy | 5-fold CV accuracy |
|---|:-:|:-:|
| KNN (k=3) | 93.3% | 95.3% |
| Decision Tree (max depth 3) | 96.7% | 96.0% |
| SVM (RBF) | 96.7% | **96.7%** |
| **Tuned Decision Tree (saved model)** | 93.3% | 94.2% (training set only) |

**Takeaway:** the SVM scored highest in cross-validation, but I chose the Decision Tree because its rules are easy to explain. Tuning did not improve its validation score, and with only 30 validation flowers, one mistake moves accuracy by 3.3 points.

### 3. Diabetes Prediction

**Goal:** flag patients likely to have diabetes, while missing as few true cases as possible.

- **Data:** Pima Indians Diabetes dataset (768 patients, 8 features, about 35% diabetic), included in the project folder.
- **Approach:** treated impossible zeros in glucose, blood pressure, BMI and insulin as missing and filled them with medians. I then scaled the features, balanced the training set with SMOTE and compared models on recall.

| Model | Accuracy | Recall (diabetic) | F1 (diabetic) |
|---|:-:|:-:|:-:|
| Majority-class baseline | 64.9% | 0.0% | 0.00 |
| Logistic Regression | 72.7% | 70.4% | 0.64 |
| Random Forest | 74.7% | 74.1% | 0.67 |
| **XGBoost** | **75.3%** | **81.5%** | **0.70** |

**Takeaway:** the baseline is 65% accurate without finding a single diabetic patient, which is why I compared models on recall. The cost is false alarms: about 4 in 10 patients flagged by XGBoost are not diabetic.

> **Disclaimer:** this is a learning project, not a medical device. Do not use it for diagnosis or treatment decisions.

## Repository structure

```text
.
├── README.md
├── House Price Prediction Model/
│   ├── House Price Prediction                 # Jupyter notebook
│   ├── README.md
│   └── california_housing_xgb_model.joblib
├── Iris Flower Classification Model/
│   ├── Notebook                               # Jupyter notebook
│   ├── README.md
│   └── model.pkl
└── Diabetes Prediction Model/
    ├── Diabetes_Prediction_Model.ipynb
    ├── README.md
    ├── diabetes_prediction_pipeline.joblib
    └── pima-indians-diabetes.csv
```

## Getting started

```bash
git clone https://github.com/taitobiprecious-gif/InternNet-AI-ML-Developer-Internship.git
cd InternNet-AI-ML-Developer-Internship
pip install "scikit-learn==1.6.1" "numpy<2.4" "pandas<3" xgboost imbalanced-learn matplotlib seaborn joblib notebook
jupyter notebook
```

Keep scikit-learn at **1.6.1**, the version the models were saved with. The Iris model failed to load in version 1.10.

**Running the notebooks**

- The House Price and Iris notebooks have no `.ipynb` extension. Add it before opening them in Jupyter.
- The House Price notebook is missing its Random Forest tuning cell, so it stops at the first comparison that uses the tuned model. The saved XGBoost model is not affected.

## Using the saved models

Run these from the repository root.

**House price**

```python
import joblib
import numpy as np
import pandas as pd

model = joblib.load("House Price Prediction Model/california_housing_xgb_model.joblib")

district = pd.DataFrame([{
    "MedInc": 4.5, "HouseAge": 28.0, "AveRooms": 5.4, "AveBedrms": 1.1,
    "Population": 1200.0, "AveOccup": 2.8, "Latitude": 34.05, "Longitude": -118.24,
}])
district["distance_to_sf"] = np.hypot(district["Latitude"] - 37.7749, district["Longitude"] + 122.4194)
district["bedrms_per_room"] = district["AveBedrms"] / district["AveRooms"]
district["income_per_capita"] = district["MedInc"] / district["AveOccup"]

print(f"${model.predict(district)[0] * 100_000:,.0f}")  # $247,778
```

**Iris species**

```python
import joblib
import pandas as pd

model = joblib.load("Iris Flower Classification Model/model.pkl")

flower = pd.DataFrame([{
    "sepal length (cm)": 5.1, "sepal width (cm)": 3.5,
    "petal length (cm)": 1.4, "petal width (cm)": 0.2,
}])
print(["setosa", "versicolor", "virginica"][model.predict(flower)[0]])  # setosa
```

**Diabetes risk**

```python
import joblib
import pandas as pd

pipeline = joblib.load("Diabetes Prediction Model/diabetes_prediction_pipeline.joblib")

patient = pd.DataFrame([{
    "Pregnancies": 6, "Glucose": 148, "BloodPressure": 72, "SkinThickness": 35,
    "Insulin": 0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50,
}])

# The pipeline scales inputs but does not fill missing values, so do that first
medians = {"Glucose": 117.0, "BloodPressure": 72.0, "Insulin": 125.0, "BMI": 32.3}
for column, median in medians.items():
    patient[column] = patient[column].replace(0, median)

print(pipeline.predict(patient.values)[0])  # 1 = diabetic, 0 = not diabetic
```

The saved diabetes pipeline scores slightly differently from the notebook's results on the same validation split: 74.7% accuracy and 83.3% recall.

## Limitations

- **House prices:** values in the dataset are capped at about $500,000, so the model cannot reliably price districts above that.
- **Iris:** the dataset is small and clean, so the scores say little about harder, real-world classification.
- **Diabetes:** nearly half of the insulin values were missing and had to be filled in, and the data covers one specific population, so results may not generalise.
- **All three:** the models were compared on the same held-out data used to report their scores, so those scores may be slightly optimistic.

## Tools

Python, pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn, Matplotlib, Seaborn, Joblib and Jupyter/Google Colab.

## Author

**Precious Atanda**, AI/ML Developer Intern at InternNet · [GitHub](https://github.com/taitobiprecious-gif)
