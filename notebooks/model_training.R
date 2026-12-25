# ==========================================================
# CROP YIELD PREDICTION USING MACHINE LEARNING IN R
# Best Prediction Model: Support Vector Regression (SVR)
# Chronological Train-Test Split: 80:20
# Training: 2011-2018 | Testing: 2019-2020
# ==========================================================

# Cell 1: Load libraries

library(dplyr)
library(e1071)
library(randomForest)
library(gbm)
library(xgboost)
library(nnet)
library(ggplot2)
library(tidyr)

# Cell 2: Load dataset

data <- read.csv(
  "D:/Sem_9_project/data/crop_yield.csv",
  stringsAsFactors = FALSE
)

# Select records from 2011 to 2020
data <- data %>%
  filter(Crop_Year >= 2011, Crop_Year <= 2020)

# Remove unwanted spaces
data$Crop <- trimws(data$Crop)
data$Season <- trimws(data$Season)
data$State <- trimws(data$State)

# Convert categorical variables into factors
data$Crop <- as.factor(data$Crop)
data$Season <- as.factor(data$Season)
data$State <- as.factor(data$State)

cat("Selected years:\n")
print(sort(unique(data$Crop_Year)))

cat("Original dataset dimensions:\n")
print(dim(data))

# Cell 3: Data cleaning

numeric_cols <- c(
  "Crop_Year",
  "Area",
  "Annual_Rainfall",
  "Fertilizer",
  "Pesticide",
  "Yield"
)

for (col in numeric_cols) {
  data[[col]] <- as.numeric(data[[col]])
}

# Remove missing and infinite values
data <- data %>%
  filter(
    if_all(all_of(numeric_cols), ~ is.finite(.x)),
    !is.na(Crop),
    !is.na(Season),
    !is.na(State),
    Yield > 0
  )



# ==========================================================
# STATE-WISE ANNUAL RAINFALL ANALYSIS AND FORECASTING
#
# Historical Data: 2011-2020
# Training Data: 2011-2018
# Testing Data: 2019-2020
# Forecasting Period: 2021-2027
# Forecasting Method: Linear Regression
# ==========================================================


# ==========================================================
# 1. LOAD LIBRARIES
# ==========================================================

library(dplyr)
library(ggplot2)
library(tidyr)


# ==========================================================
# 2. LOAD ORIGINAL DATASET
# ==========================================================

rainfall_data <- read.csv(
  "D:/Sem_9_project/data/crop_yield.csv",
  stringsAsFactors = FALSE
)


# ==========================================================
# 3. DATA PREPROCESSING
# ==========================================================

rainfall_data$State <- trimws(rainfall_data$State)

rainfall_data$Crop_Year <- as.numeric(
  rainfall_data$Crop_Year
)

rainfall_data$Annual_Rainfall <- as.numeric(
  rainfall_data$Annual_Rainfall
)


# ==========================================================
# 4. STATE-WISE YEARLY AVERAGE RAINFALL (2011-2020)
# ==========================================================

state_yearly_rainfall <- rainfall_data %>%
  filter(
    Crop_Year >= 2011,
    Crop_Year <= 2020,
    !is.na(State),
    State != "",
    is.finite(Annual_Rainfall),
    Annual_Rainfall >= 0
  ) %>%
  group_by(State, Crop_Year) %>%
  summarise(
    Annual_Rainfall = mean(
      Annual_Rainfall,
      na.rm = TRUE
    ),
    .groups = "drop"
  ) %>%
  arrange(State, Crop_Year)


cat("\nSTATE-WISE ANNUAL RAINFALL (2011-2020)\n")

print(state_yearly_rainfall, n = Inf)


# ==========================================================
# 5. SPLIT DATA INTO TRAINING AND TESTING DATA
#
# Training: 2011-2018
# Testing: 2019-2020
# ==========================================================

training_data <- state_yearly_rainfall %>%
  filter(
    Crop_Year >= 2011,
    Crop_Year <= 2018
  )

testing_data <- state_yearly_rainfall %>%
  filter(
    Crop_Year >= 2019,
    Crop_Year <= 2020
  )


cat("\nTRAINING DATA (2011-2018)\n")

print(training_data, n = Inf)


cat("\nTESTING DATA (2019-2020)\n")

print(testing_data, n = Inf)


cat("\nTRAINING DATASET SIZE:\n")
print(nrow(training_data))

cat("\nTESTING DATASET SIZE:\n")
print(nrow(testing_data))


# ==========================================================
# 6. TRAIN LINEAR REGRESSION MODEL
#    AND TEST ON UNSEEN DATA
# ==========================================================

states <- unique(state_yearly_rainfall$State)

test_predictions <- data.frame()

evaluation_results <- data.frame()


for (state in states) {

  # Extract training data for the current state

  state_train <- training_data %>%
    filter(State == state)

  # Extract testing data for the current state

  state_test <- testing_data %>%
    filter(State == state)

  # Ensure sufficient training and testing observations

  if (nrow(state_train) < 2 || nrow(state_test) == 0) {
    next
  }

  # --------------------------------------------
  # Train Linear Regression Model
  # --------------------------------------------

  rainfall_model <- lm(
    Annual_Rainfall ~ Crop_Year,
    data = state_train
  )

  # --------------------------------------------
  # Predict Rainfall on Unseen Testing Data
  # --------------------------------------------

  predicted_rainfall <- predict(
    rainfall_model,
    newdata = state_test
  )

  # Avoid negative rainfall predictions

  predicted_rainfall <- pmax(
    0,
    predicted_rainfall
  )

  actual_rainfall <- state_test$Annual_Rainfall

  # --------------------------------------------
  # Calculate Evaluation Metrics
  # --------------------------------------------

  MAE <- mean(
    abs(actual_rainfall - predicted_rainfall)
  )

  RMSE <- sqrt(
    mean((actual_rainfall - predicted_rainfall)^2)
  )

  # R-squared calculation

  R2 <- if (
    length(actual_rainfall) >= 2 &&
    sum((actual_rainfall - mean(actual_rainfall))^2) > 0
  ) {

    1 - sum(
      (actual_rainfall - predicted_rainfall)^2
    ) /
      sum(
        (actual_rainfall - mean(actual_rainfall))^2
      )

  } else {
    NA_real_
  }

  # --------------------------------------------
  # Store Evaluation Results
  # --------------------------------------------

  evaluation_results <- bind_rows(
    evaluation_results,
    data.frame(
      State = state,
      MAE = MAE,
      RMSE = RMSE,
      R2 = R2
    )
  )

  # --------------------------------------------
  # Store Actual and Predicted Rainfall
  # --------------------------------------------

  test_predictions <- bind_rows(
    test_predictions,
    data.frame(
      State = state,
      Crop_Year = state_test$Crop_Year,
      Actual_Rainfall = actual_rainfall,
      Predicted_Rainfall = predicted_rainfall
    )
  )
}


# ==========================================================
# 7. DISPLAY TESTING RESULTS
# ==========================================================

cat("\nACTUAL VS PREDICTED RAINFALL (2019-2020)\n")

print(test_predictions, row.names = FALSE)


cat("\nSTATE-WISE MODEL EVALUATION RESULTS\n")

print(evaluation_results, row.names = FALSE)


# Overall evaluation metrics

if (nrow(test_predictions) > 0) {

  overall_MAE <- mean(
    abs(
      test_predictions$Actual_Rainfall -
      test_predictions$Predicted_Rainfall
    )
  )

  overall_RMSE <- sqrt(
    mean(
      (
        test_predictions$Actual_Rainfall -
        test_predictions$Predicted_Rainfall
      )^2
    )
  )

  overall_R2 <- if (
    length(test_predictions$Actual_Rainfall) >= 2 &&
    sum(
      (
        test_predictions$Actual_Rainfall -
        mean(test_predictions$Actual_Rainfall)
      )^2
    ) > 0
  ) {

    1 - sum(
      (
        test_predictions$Actual_Rainfall -
        test_predictions$Predicted_Rainfall
      )^2
    ) /
      sum(
        (
          test_predictions$Actual_Rainfall -
          mean(test_predictions$Actual_Rainfall)
        )^2
      )

  } else {
    NA_real_
  }

  cat("\nOVERALL TESTING PERFORMANCE (2019-2020)\n")

  cat("MAE:", overall_MAE, "\n")
  cat("RMSE:", overall_RMSE, "\n")
  cat("R-squared:", overall_R2, "\n")
}


# ==========================================================
# 8. RETRAIN MODEL USING COMPLETE HISTORICAL DATA
#
# After testing, use 2011-2020 for final forecasting.
# ==========================================================

future_years <- data.frame(
  Crop_Year = 2021:2027
)

forecast_results <- data.frame()


for (state in states) {

  state_data <- state_yearly_rainfall %>%
    filter(State == state)

  # Ensure sufficient observations

  if (nrow(state_data) < 2) {
    next
  }

  # Train final model using all historical data

  final_rainfall_model <- lm(
    Annual_Rainfall ~ Crop_Year,
    data = state_data
  )

  # Predict rainfall for 2021-2027

  predictions <- predict(
    final_rainfall_model,
    newdata = future_years
  )

  # Avoid negative predictions

  predictions <- pmax(
    0,
    predictions
  )

  # Store forecast results

  result <- data.frame(
    State = state,
    Crop_Year = 2021:2027,
    Predicted_Rainfall = as.numeric(predictions)
  )

  forecast_results <- bind_rows(
    forecast_results,
    result
  )
}


# ==========================================================
# 9. DISPLAY FUTURE RAINFALL FORECAST
# ==========================================================

cat("\nSTATE-WISE RAINFALL FORECAST (2021-2027)\n")

print(forecast_results, row.names = FALSE)


# ==========================================================
# 10. SAVE TRAINING, TESTING AND FORECAST RESULTS
# ==========================================================

write.csv(
  training_data,
  "D:/Sem_9_project/data/rainfall_training_2011_2018.csv",
  row.names = FALSE
)

write.csv(
  testing_data,
  "D:/Sem_9_project/data/rainfall_testing_2019_2020.csv",
  row.names = FALSE
)

write.csv(
  test_predictions,
  "D:/Sem_9_project/data/rainfall_test_predictions.csv",
  row.names = FALSE
)

write.csv(
  evaluation_results,
  "D:/Sem_9_project/data/rainfall_evaluation_results.csv",
  row.names = FALSE
)

write.csv(
  state_yearly_rainfall,
  "D:/Sem_9_project/data/state_yearly_rainfall_2011_2020.csv",
  row.names = FALSE
)

write.csv(
  forecast_results,
  "D:/Sem_9_project/data/rainfall_forecast_2021_2027.csv",
  row.names = FALSE
)


# ==========================================================
# 11. COMBINE HISTORICAL AND FORECAST RAINFALL DATA
# ==========================================================

# Historical rainfall

historical_plot_data <- state_yearly_rainfall %>%
  mutate(
    Rainfall = Annual_Rainfall,
    Type = "Historical"
  ) %>%
  select(
    State,
    Crop_Year,
    Rainfall,
    Type
  )


# Forecast rainfall

future_plot_data <- forecast_results %>%
  mutate(
    Rainfall = Predicted_Rainfall,
    Type = "Forecast"
  ) %>%
  select(
    State,
    Crop_Year,
    Rainfall,
    Type
  )


# Combine both datasets

combined_rainfall <- bind_rows(
  historical_plot_data,
  future_plot_data
) %>%
  arrange(State, Crop_Year)


# ==========================================================
# 12. STATE-WISE ANNUAL RAINFALL GRAPH (2011-2027)
# ==========================================================

p_combined_rainfall <- ggplot(
  combined_rainfall,
  aes(
    x = Crop_Year,
    y = Rainfall,
    color = Type,
    group = interaction(State, Type)
  )
) +

  geom_line(linewidth = 0.9) +

  geom_point(size = 1.5) +

  geom_vline(
    xintercept = 2020.5,
    linetype = "dashed",
    color = "black",
    linewidth = 0.8
  ) +

  facet_wrap(~ State) +

  scale_x_continuous(
    breaks = seq(2011, 2027, by = 3),
    limits = c(2011, 2027),
    expand = expansion(mult = c(0.02, 0.02))
  ) +

  scale_color_manual(
    values = c(
      "Historical" = "blue",
      "Forecast" = "red"
    )
  ) +

  labs(
    title = "State-wise Annual Rainfall (2011-2027)",

    subtitle = paste(
      "Historical Rainfall: 2011-2020 |",
      "Linear Regression Forecast: 2021-2027"
    ),

    x = "Year",

    y = "Average Annual Rainfall",

    color = "Rainfall Type"
  ) +

  theme_minimal(base_size = 12) +

  theme(
    plot.title = element_text(
      face = "bold",
      size = 15
    ),

    plot.subtitle = element_text(size = 10),

    legend.position = "bottom",

    strip.text = element_text(
      face = "bold",
      size = 10
    ),

    axis.text.x = element_text(
      angle = 45,
      hjust = 1,
      size = 8
    )
  )


# Display graph

print(p_combined_rainfall)


# Save graph

ggsave(
  "D:/Sem_9_project/data/state_wise_annual_rainfall.png",
  plot = p_combined_rainfall,
  width = 16,
  height = 12,
  dpi = 300
)


# ==========================================================
# 13. COMPLETION MESSAGE
# ==========================================================

cat("\n============================================\n")

cat("RAINFALL ANALYSIS AND FORECASTING COMPLETED\n")

cat("Training Period : 2011-2018\n")

cat("Testing Period  : 2019-2020\n")

cat("Forecast Period : 2021-2027\n")

cat("Forecasting Model: Linear Regression\n")

cat("============================================\n")




# Log transformation of target variable
data$Yield <- log1p(data$Yield)

# Remove top 1% of log-transformed yield values
yield_limit <- quantile(
  data$Yield,
  0.99,
  na.rm = TRUE
)

data <- data %>%
  filter(Yield < yield_limit)

# Remove Production from model dataset
data <- data %>%
  select(-Production)

cat("Dataset dimensions after cleaning:\n")
print(dim(data))

# Cell 4: Chronological train-test split

data <- data %>%
  arrange(Crop_Year)

years <- sort(unique(data$Crop_Year))

n_train_years <- floor(length(years) * 0.80)

train_years <- years[1:n_train_years]

test_years <- years[
  (n_train_years + 1):length(years)
]

train_data <- data %>%
  filter(Crop_Year %in% train_years)

test_data <- data %>%
  filter(Crop_Year %in% test_years)

cat("\nTraining years:\n")
print(train_years)

cat("\nTesting years:\n")
print(test_years)

cat("\nTraining rows:", nrow(train_data), "\n")
cat("Testing rows:", nrow(test_data), "\n")

# Store factor levels for future predictions
factor_levels <- list(
  Crop = levels(data$Crop),
  Season = levels(data$Season),
  State = levels(data$State)
)

# Cell 5: One-hot encoding
# Crop_Year is excluded from the model predictors

X_train <- model.matrix(
  Yield ~ . - Crop_Year,
  data = train_data
)[, -1, drop = FALSE]

X_test <- model.matrix(
  Yield ~ . - Crop_Year,
  data = test_data
)[, -1, drop = FALSE]

# Align test columns with training columns

missing_cols <- setdiff(
  colnames(X_train),
  colnames(X_test)
)

for (col in missing_cols) {
  X_test <- cbind(
    X_test,
    setNames(
      data.frame(rep(0, nrow(X_test))),
      col
    )
  )
}

extra_cols <- setdiff(
  colnames(X_test),
  colnames(X_train)
)

if (length(extra_cols) > 0) {
  X_test <- X_test[
    ,
    !colnames(X_test) %in% extra_cols,
    drop = FALSE
  ]
}

X_test <- X_test[
  ,
  colnames(X_train),
  drop = FALSE
]

# Remove zero-variance features
feature_sd <- apply(X_train, 2, sd)

keep_cols <- is.finite(feature_sd) & feature_sd > 0

X_train <- X_train[, keep_cols, drop = FALSE]
X_test <- X_test[, keep_cols, drop = FALSE]

# Store feature names
feature_columns <- colnames(X_train)

# Feature scaling using training data only
x_center <- colMeans(X_train)
x_scale <- apply(X_train, 2, sd)

X_train_scaled <- scale(
  X_train,
  center = x_center,
  scale = x_scale
)

X_test_scaled <- scale(
  X_test,
  center = x_center,
  scale = x_scale
)

# Target variables
y_train <- as.numeric(train_data$Yield)
y_test <- as.numeric(test_data$Yield)

# Cell 6: Evaluation metrics
# Metrics are calculated on original yield scale

calculate_metrics <- function(actual_log, predicted_log) {

  actual <- expm1(actual_log)
  predicted <- expm1(predicted_log)

  predicted <- pmax(predicted, 0)

  mae <- mean(abs(actual - predicted))

  rmse <- sqrt(
    mean((actual - predicted)^2)
  )

  ss_res <- sum((actual - predicted)^2)

  ss_tot <- sum(
    (actual - mean(actual))^2
  )

  r2 <- if (ss_tot == 0) {
    NA_real_
  } else {
    1 - (ss_res / ss_tot)
  }

  data.frame(
    MAE = mae,
    RMSE = rmse,
    R2 = r2
  )
}

# Cell 7: Linear Regression

X_train_df <- as.data.frame(X_train_scaled)
X_test_df <- as.data.frame(X_test_scaled)

lr_train <- data.frame(
  Yield = y_train,
  X_train_df,
  check.names = FALSE
)

lr_model <- lm(
  Yield ~ .,
  data = lr_train
)

pred_lr <- predict(
  lr_model,
  newdata = X_test_df
)

metrics_lr <- calculate_metrics(
  y_test,
  pred_lr
)

print(metrics_lr)

# Cell 8: Support Vector Regression (SVR)

set.seed(42)

svr_model <- svm(
  x = X_train_df,
  y = y_train,
  type = "eps-regression",
  kernel = "radial",
  cost = 10,
  epsilon = 0.1,
  scale = FALSE
)

pred_svr <- predict(
  svr_model,
  newdata = X_test_df
)

metrics_svr <- calculate_metrics(
  y_test,
  pred_svr
)

cat("\nSVR Metrics:\n")
print(metrics_svr)

# Cell 9: Random Forest

set.seed(42)

rf_model <- randomForest(
  x = X_train_df,
  y = y_train,
  ntree = 500,
  mtry = max(
    1,
    floor(sqrt(ncol(X_train_df)))
  ),
  importance = TRUE
)

pred_rf <- predict(
  rf_model,
  newdata = X_test_df
)

metrics_rf <- calculate_metrics(
  y_test,
  pred_rf
)

print(metrics_rf)

# Cell 10: Gradient Boosting

set.seed(42)

gbm_train <- X_train_df
gbm_test <- X_test_df

gbm_train$Yield <- y_train

gbm_model <- gbm(
  Yield ~ .,
  data = gbm_train,
  distribution = "gaussian",
  n.trees = 1000,
  interaction.depth = 7,
  shrinkage = 0.03,
  n.minobsinnode = 10,
  bag.fraction = 0.8,
  train.fraction = 1,
  verbose = FALSE
)

pred_gbm <- predict(
  gbm_model,
  newdata = gbm_test,
  n.trees = 1000
)

metrics_gbm <- calculate_metrics(
  y_test,
  pred_gbm
)

print(metrics_gbm)

# Cell 11: XGBoost

X_train_xgb <- as.matrix(X_train_scaled)
X_test_xgb <- as.matrix(X_test_scaled)

dtrain <- xgb.DMatrix(
  data = X_train_xgb,
  label = y_train
)

dtest <- xgb.DMatrix(
  data = X_test_xgb,
  label = y_test
)

set.seed(42)

xgb_model <- xgb.train(
  params = list(
    objective = "reg:squarederror",
    eval_metric = "rmse",
    eta = 0.03,
    max_depth = 7,
    subsample = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 1,
    lambda = 1
  ),
  data = dtrain,
  nrounds = 1100,
  verbose = 0
)

pred_xgb <- predict(
  xgb_model,
  newdata = dtest
)

metrics_xgb <- calculate_metrics(
  y_test,
  pred_xgb
)

print(metrics_xgb)

# Cell 12: Artificial Neural Network

set.seed(42)

ann_model <- nnet(
  x = as.matrix(X_train_scaled),
  y = y_train,
  size = 32,
  linout = TRUE,
  decay = 0.001,
  maxit = 300,
  trace = TRUE,
  MaxNWts = 100000
)

pred_ann <- as.numeric(
  predict(
    ann_model,
    newdata = as.matrix(X_test_scaled),
    type = "raw"
  )
)

metrics_ann <- calculate_metrics(
  y_test,
  pred_ann
)

print(metrics_ann)

# Cell 13: Model comparison

results <- data.frame(
  Model = c(
    "SVR",
    "XGBoost",
    "ANN",
    "Gradient Boosting",
    "Random Forest",
    "Linear Regression"
  ),

  MAE = c(
    metrics_svr$MAE,
    metrics_xgb$MAE,
    metrics_ann$MAE,
    metrics_gbm$MAE,
    metrics_rf$MAE,
    metrics_lr$MAE
  ),

  RMSE = c(
    metrics_svr$RMSE,
    metrics_xgb$RMSE,
    metrics_ann$RMSE,
    metrics_gbm$RMSE,
    metrics_rf$RMSE,
    metrics_lr$RMSE
  ),

  R2 = c(
    metrics_svr$R2,
    metrics_xgb$R2,
    metrics_ann$R2,
    metrics_gbm$R2,
    metrics_rf$R2,
    metrics_lr$R2
  )
)

results <- results %>%
  arrange(RMSE)

cat("\nModel Performance Comparison:\n")
print(results, row.names = FALSE)

cat(
  "\nBest model by RMSE:",
  results$Model[which.min(results$RMSE)],
  "\n"
)

cat(
  "Best model by MAE:",
  results$Model[which.min(results$MAE)],
  "\n"
)

cat(
  "Best model by R-squared:",
  results$Model[which.max(results$R2)],
  "\n"
)


# SVR actual vs predicted - log scale
library(ggplot2)

svr_plot_data <- data.frame(
  Actual = as.numeric(y_test),
  Predicted = as.numeric(pred_svr)
)

# Remove invalid values
svr_plot_data <- svr_plot_data[
  is.finite(svr_plot_data$Actual) &
  is.finite(svr_plot_data$Predicted),
]

axis_min <- min(svr_plot_data$Actual, svr_plot_data$Predicted)
axis_max <- max(svr_plot_data$Actual, svr_plot_data$Predicted)

p_svr <- ggplot(
  svr_plot_data,
  aes(x = Actual, y = Predicted)
) +
  geom_point(
    aes(color = "Predicted Yield"),
    alpha = 0.5,
    size = 2
  ) +
  geom_abline(
    aes(
      intercept = 0,
      slope = 1,
      color = "Actual Yield"
    ),
    linetype = "dashed",
    linewidth = 1.1
  ) +
  scale_color_manual(
    name = "Legend",
    values = c(
      "Predicted Yield" = "#427b42",
      "Actual Yield" = "#e13711"
    )
  ) +
  coord_equal(
    xlim = c(axis_min, axis_max),
    ylim = c(axis_min, axis_max)
  ) +
  labs(
    title = "SVR: Actual vs Predicted Yield",
    subtitle = "Log-transformed yield values",
    x = "Actual Log Yield",
    y = "Predicted Log Yield"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    axis.title = element_text(face = "bold"),
    legend.position = c(0.02, 0.98),
    legend.justification = c(0, 1),
    legend.background = element_rect(
      fill = "white",
      color = "grey70"
    ),
    panel.grid.minor = element_blank()
  )

# Display graph
print(p_svr)

# Cell 15: Save preprocessed dataset

write.csv(
  data,
  "D:/Sem_9_project/data/preprocessed_crop_yield.csv",
  row.names = FALSE
)

# Cell 16: Save trained models and preprocessing objects

saveRDS(
  list(
    results = results,

    # Best prediction model
    svr_model = svr_model,
    metrics_svr = metrics_svr,
    pred_svr = pred_svr,

    # Other models for comparison
    lr_model = lr_model,
    rf_model = rf_model,
    gbm_model = gbm_model,
    xgb_model = xgb_model,
    ann_model = ann_model,

    # Preprocessing information
    x_center = x_center,
    x_scale = x_scale,
    feature_columns = feature_columns,
    factor_levels = factor_levels,

    # Valid combinations for dropdowns
    valid_combinations = train_data %>%
      distinct(State, Season, Crop) %>%
      arrange(State, Season, Crop),

    # Evaluation information
    y_test = y_test,
    pred_lr = pred_lr,
    pred_rf = pred_rf,
    pred_gbm = pred_gbm,
    pred_xgb = pred_xgb,
    pred_ann = pred_ann
  ),

  file = "D:/Sem_9_project/notebooks/trained_objects.rds"
)

cat("\nAll models and preprocessing objects saved successfully!\n")

