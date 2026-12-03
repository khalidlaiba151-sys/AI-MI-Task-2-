# Build and Compare Machine Learning Models: Air Quality in India (2015-2020)

**Devixo Solutions AI/ML Internship Program, Task 02: Build and Compare Machine Learning Models**

Author: **Laiba Khalid**

## Project Objective
Build several machine learning models for a real-world problem, evaluate them with suitable metrics, compare them, and select the best one. Two problems are solved on the same air-quality data used in Task 01:
- **Regression:** predict the numeric AQI value.
- **Classification:** predict the AQI category (Good, Satisfactory, Moderate, Poor, Very Poor, Severe).

## Dataset Description
Daily air-quality readings of Indian cities (`city_day.csv`, 29,531 rows). Each row is one city on one day, with pollutant measurements (PM2.5, PM10, NO, NO2, NOx, NH3, CO, SO2, O3, Benzene, Toluene), the AQI and the AQI category. After cleaning, 24,307 records remain.

## Dataset Source
Kaggle: [Air Quality Data in India (2015 - 2020)](https://www.kaggle.com/datasets/rohanrao/air-quality-data-in-india) by Rohan Rao (data from the Central Pollution Control Board, India). Only `city_day.csv` is used (same as Task 01).

## Technologies and Libraries Used
Python 3, Jupyter Notebook / Google Colab, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, XGBoost

## Project Workflow
1. **Preprocessing:** removed duplicates, dropped Xylene (too many missing values), dropped rows with missing AQI / AQI_Bucket and AQI above 500, filled missing pollutants with city-wise medians, extracted Year and Month from the date, one-hot encoded City, scaled numeric features (StandardScaler fitted on training data only).
2. **Split:** 80/20 stratified train/test split (19,445 train rows, 4,862 test rows, 38 features).
3. **Models:** Linear / Logistic Regression, Decision Tree, Random Forest, KNN, SVM (SVR / SVC), XGBoost.
4. **Evaluation:** MAE, MSE, RMSE, R2 for regression; Accuracy, Precision, Recall, F1 (weighted) for classification; training time; confusion matrix.
5. **Comparison and conclusion**, plus bonus hyperparameter tuning (RandomizedSearchCV on Random Forest).

## Results

**Regression (predicting AQI)**

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| XGBoost | 16.69 | 26.94 | 0.931 |
| Random Forest | 16.96 | 27.41 | 0.929 |
| SVM (SVR) | 17.04 | 28.29 | 0.924 |
| KNN | 19.65 | 30.76 | 0.910 |
| Linear Regression | 25.57 | 38.20 | 0.861 |
| Decision Tree | 23.87 | 38.76 | 0.857 |

**Classification (predicting AQI category)**

| Model | Accuracy | F1 score |
|---|---|---|
| XGBoost | 0.815 | 0.814 |
| Random Forest | 0.814 | 0.813 |
| SVM (SVC) | 0.800 | 0.799 |
| Logistic Regression | 0.769 | 0.765 |
| KNN | 0.766 | 0.764 |
| Decision Tree | 0.727 | 0.727 |

(Training times depend on the machine, see the notebook.)

**Hyperparameter tuning (bonus, Random Forest):** regression R2 stayed at 0.929; classification F1 improved from 0.813 to 0.815 (accuracy 0.817).

## Major Findings
- XGBoost was the best model for both problems (R2 0.931, F1 0.814); Random Forest was almost as good.
- Tree-based ensembles beat Linear Regression because the link between pollutants and AQI is not linear.
- Most classification mistakes are between neighbouring AQI categories (for example Satisfactory vs Moderate).
- AQI is calculated from pollutant levels, so a high R2 is expected.

## Project Structure
```
Task_02_AI_ML/
  dataset/    city_day.csv
  notebook/   Task_02_ML_Models.ipynb
  images/     model_comparison.png, confusion_matrix_best_classifier.png
  report/     Task_02_Report.pdf
  requirements.txt
  README.md
```

## How to Run the Project
```bash
pip install -r requirements.txt
jupyter notebook notebook/Task_02_ML_Models.ipynb
```
The notebook also runs in Google Colab: upload `city_day.csv` next to the notebook and run all cells. (SVM and the tuning cells can take a few minutes.)

## Student / Author
Laiba Khalid
