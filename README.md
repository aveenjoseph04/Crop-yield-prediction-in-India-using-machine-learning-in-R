# Crop Yield Prediction in India Using Machine Learning in R

A machine learning project that analyzes agricultural data from Indian states and predicts crop yield using multiple regression and ensemble learning algorithms. The project also includes a state-wise annual rainfall analysis and an interactive dashboard developed using **R Shiny**.

## Project Overview

Agriculture plays an important role in India's economy. Crop yield is influenced by several factors, including cultivated area, annual rainfall, fertilizer usage, pesticide usage, crop type, season, and geographical location.

This project applies machine learning techniques to historical agricultural data to estimate crop yield and compare the performance of different prediction models.

The project is developed using **R in Visual Studio Code (VS Code)**.

## Objectives

- Analyze agricultural crop yield data from Indian states.
- Perform data preprocessing and feature transformation.
- Apply and compare multiple machine learning algorithms.
- Identify a suitable model for crop yield prediction.
- Develop an interactive dashboard for new-input yield estimation.
- Analyze the relationship between numerical agricultural inputs and predicted yield.
- Examine historical annual rainfall patterns and generate state-wise rainfall forecasts.

## Dataset

**Dataset:** Agricultural Crop Yield in Indian States Dataset

The dataset contains agricultural information from Indian states covering the period **1997–2020**.

- Total records: 19,689
- Total attributes: 10
- Modeling period: 2011–2020

### Dataset Attributes

| Attribute | Description |
|---|---|
| Crop | Name of the crop |
| Crop_Year | Year of cultivation |
| Season | Agricultural season |
| State | Indian state |
| Area | Cultivated area |
| Production | Crop production |
| Annual_Rainfall | Annual rainfall |
| Fertilizer | Fertilizer usage |
| Pesticide | Pesticide usage |
| Yield | Crop yield (target variable) |

**Note:** Production is excluded from the prediction features to avoid target leakage because crop yield is derived from production and cultivated area.

## Technologies Used

- **Programming Language:** R
- **Development Environment:** Visual Studio Code
- **Dashboard:** Shiny
- **Data Visualization:** ggplot2
- **Data Manipulation:** dplyr, tidyr
- **Machine Learning:** e1071, randomForest, gbm, xgboost, nnet

## Machine Learning Algorithms

Six machine learning algorithms are implemented and compared:

1. Linear Regression
2. Support Vector Regression (SVR)
3. Random Forest
4. Gradient Boosting Machine (GBM)
5. Extreme Gradient Boosting (XGBoost)
6. Artificial Neural Network (ANN)

### Model Evaluation

The models are evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

**Best prediction model:** Support Vector Regression (SVR) with an RBF kernel, selected for new-input yield estimation in the Shiny dashboard.

## Data Preprocessing

The project applies the following preprocessing steps:

- Handling missing and invalid values.
- Removing non-finite and non-positive yield records.
- Cleaning categorical variables.
- Applying logarithmic transformation to the target variable.
- Removing extreme target values.
- Removing the Production column to prevent data leakage.
- Converting categorical variables into numerical features.
- Removing zero-variance features.
- Standardizing numerical features.

A chronological training and testing split is used:

| Dataset | Years |
|---|---|
| Training | 2011–2018 |
| Testing | 2019–2020 |

## Interactive Shiny Dashboard

The project includes an interactive dashboard developed using R Shiny.

### Dashboard Modules

**1. Dataset Overview**
- Explore the agricultural dataset.
- View dataset information and summary statistics.

**2. Crop Yield Prediction**
- Select crop, season, and state.
- Enter agricultural input values.
- Estimate crop yield using the trained SVR model.

**3. SVR Evaluation**
- Examine the performance of the selected SVR model.
- View prediction evaluation results.

**4. Model Comparison**
- Compare the performance of all six machine learning algorithms.
- Evaluate models using MAE, RMSE, and R².

**5. Numerical Input Impact Analysis**
- Analyze how changes in Area, Annual_Rainfall, Fertilizer, and Pesticide affect model-predicted yield.
- Explore predicted responses across different states.

*Note: Numerical input impact analysis represents the behavior of the trained model. It should not be interpreted as proof of real-world causation.*

## State-wise Annual Rainfall Analysis

In addition to crop yield prediction, the project includes a rainfall analysis module.

The module performs:

- State-wise annual rainfall analysis.
- Historical rainfall visualization.
- Linear Regression modeling for individual states.
- Training using rainfall data from 2011–2018.
- Testing using rainfall data from 2019–2020.
- Annual rainfall forecasting for 2021–2027.
- Exporting rainfall evaluation results and forecast datasets as CSV files.

## Project Folder Structure

The following structure reflects the project organization in Visual Studio Code:

```text
SEM_9_PROJECT/
│
├── data/
│   ├── crop_yield.csv
│   ├── preprocessed_crop_yield.csv
│   ├── rainfall_evaluation_results.csv
│   ├── rainfall_forecast_2021_2027.csv
│   ├── rainfall_test_predictions.csv
│   ├── rainfall_testing_2019_2020.csv
│   ├── rainfall_training_2011_2018.csv
│   ├── state_wise_annual_rainfall.png
│   └── state_yearly_rainfall_2011_2020.csv
│
├── notebooks/
│   ├── app.R
│   ├── model_training.R
│   ├── new.ipynb
│   ├── packages.ipynb
│   └── trained_objects.rds
│
├── Rplots.pdf
│
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Install Required R Packages

Open R or the VS Code R terminal and execute:

```r
install.packages(c(
  "shiny",
  "ggplot2",
  "dplyr",
  "tidyr",
  "e1071",
  "randomForest",
  "gbm",
  "xgboost",
  "nnet"
))
```

### 3. Prepare the Project Files

Ensure that the dataset and required model files are available in their respective folders.

The dashboard uses the trained model object:

```text
notebooks/trained_objects.rds
```

The model-training script should be executed first if the trained model object needs to be generated again.

### 4. Run the Model Training Script

Open the project in VS Code and execute:

```r
source("notebooks/model_training.R")
```

### 5. Run the Shiny Dashboard

Execute:

```r
 & "C:\Program Files\R\R-4.5.1\bin\Rscript.exe" -e "shiny::runApp('D:/Sem_9_project/notebooks/app.R')"
```


## Key Features

- Agricultural dataset analysis.
- Data preprocessing and feature transformation.
- Implementation of six machine learning algorithms.
- Comparative model evaluation.
- SVR-based crop yield estimation.
- Interactive R Shiny dashboard.
- Numerical input impact analysis.
- State-wise annual rainfall analysis.
- Rainfall forecasting for 2021–2027.
- CSV and graphical output generation.

## Future Enhancements

- Incorporate additional agricultural and environmental factors.
- Explore advanced machine learning and deep learning models.
- Improve prediction performance with additional historical data.
- Extend rainfall forecasting techniques.
- Deploy the Shiny dashboard online.

## Author

**Aveen Joseph**

Integrated M.Sc. Computer Science  
Artificial Intelligence and Machine Learning

**Project:** Crop Yield Prediction in India Using Machine Learning in R

---

*Developed as an academic machine learning project.*
