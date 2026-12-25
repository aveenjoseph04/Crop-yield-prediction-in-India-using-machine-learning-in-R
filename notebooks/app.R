# ==========================================================
# CROP YIELD PREDICTION DASHBOARD
# New-input yield estimation: Support Vector Regression (SVR)
# Comparison: All 6 ML Models
# ==========================================================

library(shiny)
library(ggplot2)
library(dplyr)
library(tidyr)
library(e1071)

# ==========================================================
# 1. LOAD TRAINED MODEL OBJECTS
# ==========================================================

model_bundle <- readRDS(
  "D:/Sem_9_project/notebooks/trained_objects.rds"
)

results <- model_bundle$results
metrics_svr <- model_bundle$metrics_svr

svr_model <- model_bundle$svr_model

y_test <- model_bundle$y_test
pred_svr <- model_bundle$pred_svr

x_center <- model_bundle$x_center
x_scale <- model_bundle$x_scale

feature_columns <- model_bundle$feature_columns
factor_levels <- model_bundle$factor_levels

valid_combinations <- model_bundle$valid_combinations

required_svr_objects <- c(
  "results", "metrics_svr", "svr_model", "y_test", "pred_svr",
  "x_center", "x_scale", "feature_columns", "factor_levels",
  "valid_combinations"
)
missing_svr_objects <- setdiff(required_svr_objects, names(model_bundle))
if (length(missing_svr_objects) > 0) {
  stop(paste0(
    "The trained_objects.rds file is missing SVR objects: ",
    paste(missing_svr_objects, collapse = ", "),
    ". Update the saveRDS() block in model_training_no_year.R and run it again."
  ))
}


# ==========================================================
# 2. LOAD PREPROCESSED DATASET
# ==========================================================

trend_data <- read.csv(
  "D:/Sem_9_project/data/preprocessed_crop_yield.csv",
  stringsAsFactors = FALSE
)

trend_data$Crop <- trimws(trend_data$Crop)
trend_data$Season <- trimws(trend_data$Season)
trend_data$State <- trimws(trend_data$State)

trend_data$Crop_Year <- as.numeric(trend_data$Crop_Year)
trend_data$Yield <- as.numeric(trend_data$Yield)

trend_data <- trend_data %>%
  filter(
    !is.na(Crop),
    !is.na(Season),
    !is.na(State),
    is.finite(Crop_Year),
    is.finite(Yield),
    Yield > 0
  )

cat("Preprocessed dataset loaded successfully.\n")
cat("Rows:", nrow(trend_data), "\n")
cat("Columns:", ncol(trend_data), "\n")

rm(model_bundle)

# ==========================================================
# 3. USER INTERFACE
# ==========================================================

ui <- navbarPage(
  title = "Crop Yield Prediction",
  header = tags$head(
    tags$style(HTML("

      /* Navigation bar */

      .navbar-default {
        background-color: #00695C !important;
        border-color: #00695C !important;
      }

      .navbar-default .navbar-brand,
      .navbar-default .navbar-nav > li > a {
        color: white !important;
      }

      .navbar-default .navbar-nav > .active > a,
      .navbar-default .navbar-nav > .active > a:hover,
      .navbar-default .navbar-nav > .active > a:focus {
        background-color: #004D40 !important;
        color: white !important;
      }

      .navbar-default .navbar-nav > li > a:hover {
        background-color: #008577 !important;
        color: white !important;
      }

      /* Headings */

      h2, h3, h4 {
        color: #00695C;
        font-weight: bold;
      }

      /* Dashboard background */

      body {
        background-color: #F4F8F7;
      }

      /* Panels */

      .well {
        background-color: white;
        border: 1px solid #D6E5E1;
        border-radius: 6px;
      }

      /* Input focus */

      .form-control:focus {
        border-color: #00695C;
        box-shadow: 0 0 5px rgba(0,105,92,0.3);
      }

      /* Table headers */

      .table thead th {
        background-color: #00695C;
        color: white;
      }

      /* Comparison table */

      .comparison-table {
        width: 100% !important;
        font-size: 20px;
        border-collapse: collapse;
        background-color: white;
      }

      .comparison-table th {
        background-color: #00695C;
        color: white;
        padding: 18px;
        text-align: center;
      }

      .comparison-table td {
        padding: 18px;
        text-align: center;
        border: 1px solid #D6E5E1;
      }

      .comparison-table tr:nth-child(even) {
        background-color: #EAF4F2;
      }

      .comparison-table td:first-child {
        font-weight: bold;
        color: #004D40;
        text-align: left;
      }

      /* Prediction result */

      .prediction-result {
        background-color: #E0F2F1;
        border-left: 5px solid #00695C;
        padding: 20px;
        border-radius: 6px;
      }

      /* Responsive table */

      .table-responsive {
        width: 100%;
        overflow-x: auto;
      }

      /* Compact model comparison table */
      #metrics_table table {
        width: 100% !important;
        font-size: 13px;
        margin-bottom: 4px;
      }

      #metrics_table th, #metrics_table td {
        padding: 5px 8px !important;
        text-align: center;
        white-space: nowrap;
      }

      #metrics_table th {
        background-color: #00695C;
        color: white;
      }

      /* Buttons */

      .btn-success {
        background-color: #00695C;
        border-color: #00695C;
      }

      .btn-success:hover {
        background-color: #004D40;
        border-color: #004D40;
      }

    "))
  ),

  # ========================================================
  # PAGE 1: DATASET OVERVIEW
  # ========================================================

  tabPanel(
    "Dataset Overview",
    h2(
      "Dataset Overview",
      style = "text-align: center; color: #00695C;"
    ),
    br(),

    # ROW 1: INTRODUCTION AND KEY FEATURES

    fluidRow(
      # INTRODUCTION
      column(
        6,
        wellPanel(
          style = "padding: 0; background: white;",
          div(
            style = "
              background: #00695C;
              color: white;
              padding: 10px;
              font-weight: bold;
            ",
            "Introduction"
          ),
          div(
            style = "padding: 15px;",
            p(
              "This project focuses on predicting crop yield across different states in India using Machine Learning techniques implemented in R."
            ),
            p(
              "The study utilizes historical agricultural data to analyze the relationship between crop characteristics and agricultural factors such as cultivated area, annual rainfall, fertilizer usage and pesticide usage. Six machine learning regression algorithms are implemented and evaluated to identify the best-performing model for crop yield prediction."
            )
          )
        )
      ),

      # KEY FEATURES

      column(
        6,
        wellPanel(
          style = "padding: 0; background: white;",
          div(
            style = "
              background: #00695C;
              color: white;
              padding: 10px;
              font-weight: bold;
            ",
            "Key Features"
          ),
          div(
            style = "padding: 15px;",
            p("The original dataset contains 10 columns:"),
            tags$ul(
              tags$li("Crop"),
              tags$li("Crop_Year"),
              tags$li("Season"),
              tags$li("State"),
              tags$li("Area"),
              tags$li("Production"),
              tags$li("Annual_Rainfall"),
              tags$li("Fertilizer"),
              tags$li("Pesticide"),
              tags$li("Yield")
            )
          )
        )
      )
    ),

    # ROW 2: DATASET DETAILS

    fluidRow(
      column(
        12,
        wellPanel(
          style = "padding: 0; background: white;",
          div(
            style = "
              background: #00695C;
              color: white;
              padding: 10px;
              font-weight: bold;
            ",
            "Dataset Details"
          ),
          div(
            style = "padding: 15px;",
            h4("Agricultural Crop Yield in Indian States Dataset"),
            p(
              "Crop yields of Indian States and Union
              Territories from 1997 to 2020."
            ),
            h4("About Dataset"),
            p(
              "This dataset provides historical agricultural information
              that can be used to study crop productivity and develop machine learning
               models for crop yield prediction. It includes information about crop types,
               cultivation years, cropping seasons, geographical locations, cultivated areas,
                production quantities, annual rainfall, fertilizer usage, pesticide usage and crop yields."
            ),
            p(
              "For this project, records from 2011 to 2020 are selected for data preprocessing,
              model training and evaluation. The dataset is cleaned and transformed before being
              used to develop the machine learning models."
            ),
            h4("Columns Description"),
            tags$ul(
              tags$li(
                tags$b("Crop: "),
                "The name of the crop cultivated."
              ),
              tags$li(
                tags$b("Crop_Year: "),
                "The year in which the crop was grown."
              ),
              tags$li(
                tags$b("Season: "),
                "The specific cropping season such as
                Kharif, Rabi or Whole Year."
              ),
              tags$li(
                tags$b("State: "),
                "The Indian state where the crop was cultivated."
              ),
              tags$li(
                tags$b("Area: "),
                "The total land area under cultivation
                in hectares."
              ),
              tags$li(
                tags$b("Production: "),
                "The quantity of crop production
                in metric tons."
              ),
              tags$li(
                tags$b("Annual_Rainfall: "),
                "The annual rainfall received in millimeters."
              ),
              tags$li(
                tags$b("Fertilizer: "),
                "The total amount of fertilizer used
                in kilograms."
              ),
              tags$li(
                tags$b("Pesticide: "),
                "The total amount of pesticide used
                in kilograms."
              ),
              tags$li(
                tags$b("Yield: "),
                "The calculated crop yield (production per unit area)."
              )
            ),
            h4("Use Cases"),
            p(
              "This dataset is useful for agricultural researchers,
               analysts and data scientists interested in understanding
               crop productivity and developing predictive models."
            ),
            p(
              "It helps analyze the relationship between agricultural
              factors and crop yield across different crops and Indian states."
            ),
            p(
              "Machine learning techniques can be applied to estimate crop yield
              based on crop characteristics and agricultural input parameters,
              supporting data-driven agricultural analysis and decision-making."
            ),
          )
        )
      )
    ),

    # DATASET SUMMARY
  ),

  # ========================================================
  # PAGE 2: CROP YIELD PREDICTION
  # ========================================================

  tabPanel(
    "Crop Yield Prediction",
    h2(
      "Crop Yield Prediction",
      style = "text-align: center; color: #00695C;"
    ),
    p(
      "Estimate crop yield using the trained Support Vector Regression (SVR) model.",
      style = "text-align: center;"
    ),
    br(),
    sidebarLayout(
      sidebarPanel(
        h4("Select Prediction Details"),
        selectInput(
          "future_state",
          "Select State",
          choices = sort(factor_levels$State)
        ),
        selectInput(
          "future_season",
          "Select Season",
          choices = character(0)
        ),
        selectInput(
          "future_crop",
          "Select Crop",
          choices = character(0)
        ),
        h4("Agricultural Features"),
        numericInput(
          "future_area",
          "Area (hectares)",
          value = 1000,
          min = 0.000001,
          step = 1
        ),
        numericInput(
          "future_rainfall",
          "Annual Rainfall (mm)",
          value = NULL,
          min = 0,
          step = 1
        ),
        numericInput(
          "future_fertilizer",
          "Fertilizer(kilograms)",
          value = NULL,
          min = 0,
          step = 1
        ),
        numericInput(
          "future_pesticide",
          "Pesticide(kilograms)",
          value = NULL,
          min = 0,
          step = 1
        ),
        br(),
        actionButton(
          "predict_future",
          "Predict Crop Yield",
          class = "btn-success",
          style = "
            background-color: #00695C;
            color: white;
            width: 100%;
            font-weight: bold;
          "
        )
      ),
      mainPanel(
        h3("Prediction Result"),
        wellPanel(
          style = "
            background-color: white;
            border: 1px solid #D6E5E1;
            text-align: center;
            padding: 30px;
          ",
          uiOutput("future_prediction_result")
        ),
        br(),
        h4("Prediction Information"),
        p(
          "The yield estimate is generated using the previously trained SVR model."
        ),
        p(
          "The model internally predicts log-transformed
          yield, which is converted back to actual yield
          using the inverse log transformation."
        ),
      )
    )
  ),

  # ========================================================
  # PAGE 3: SVR EVALUATION
  # ========================================================

  tabPanel(
    "SVR Evaluation",
    h2(
      "Support Vector Regression (SVR) Evaluation",
      style = "text-align: center;"
    ),
    br(),
    fluidRow(
      column(
        4,
        wellPanel(
          h4("MAE"),
          h3(
            textOutput("svr_mae"),
            style = "color:#00695C;"
          )
        )
      ),
      column(
        4,
        wellPanel(
          h4("RMSE"),
          h3(
            textOutput("svr_rmse"),
            style = "color:#00695C;"
          )
        )
      ),
      column(
        4,
        wellPanel(
          h4("R-squared"),
          h3(
            textOutput("svr_r2"),
            style = "color:#00695C;"
          )
        )
      )
    ),
    br(),
    h3("Actual vs Predicted Yield"),
    p(
      "The graph compares actual and predicted yield
      values on the log-transformed scale."
    ),
    plotOutput(
      "actual_predicted_plot",
      height = "420px",
      width = "100%"
    ),
    br(),
  ),

  # ========================================================
  # PAGE 4: MODEL COMPARISON
  # ========================================================

  tabPanel(
    "Model Comparison",
    h2(
      "Comparison of Six ML Models",
      style = "text-align: center;"
    ),
    p(
      "Lower MAE and RMSE are better.
      Higher R-squared is better."
    ),
    br(),
    h3("Model Performance Comparison"),
    plotOutput(
      "comparison_plot",
      height = "480px",
      width = "100%"
    ),
    br(),
    h3(
      "Model Performance Table",
      style = "font-size: 20px; margin-top: 8px;"
    ),
    div(
      class = "table-responsive",
      tableOutput("metrics_table")
    ),
    br(),
    h3(
      style = "font-size: 20px; margin-top: 8px;",
      "Best Performing Model"
    ),
    wellPanel(
      style = "
        background-color: #E0F2F1;
        border-left: 5px solid #00695C;
        padding: 8px 12px;
      ",
      uiOutput("best_model")
    )
  ),


  # ========================================================
  # PAGE 5: NUMERICAL INPUT IMPACT ANALYSIS
  # ========================================================

  tabPanel(
    "Numerical Input Impact Analysis",
    h2(
      "Numerical Input Impact Analysis",
      style = "text-align: center; color: #00695C;"
    ),
    p(
      "Analyze how changes in agricultural numerical inputs ",
      "influence the predicted crop yield across Indian states.",
      style = "text-align: center;"
    ),
    br(),
    sidebarLayout(
      sidebarPanel(
        h4(
          "Analysis Settings",
          style = "color: #00695C;"
        ),
        selectInput(
          "impact_crop",
          "Select Crop",
          choices = sort(unique(valid_combinations$Crop))
        ),
        selectInput(
          "impact_season",
          "Select Season",
          choices = character(0)
        ),
        selectInput(
          "impact_variable",
          "Select Numerical Input",
          choices = c(
            "Area (hectares)" = "Area",
            "Annual Rainfall (mm)" = "Annual_Rainfall",
            "Fertilizer (kilograms)" = "Fertilizer",
            "Pesticide (kilograms)" = "Pesticide"
          ),
          selected = "Annual_Rainfall"
        ),
        hr(),
        h4("Analysis Information"),
        p(
          "The analysis covers all available states ",
          "for the selected crop and season."
        ),
        p(
          "One numerical input is changed at a time, ",
          "while the other inputs remain fixed at ",
          "their state-specific median values."
        ),
        br(),
        actionButton(
          "run_impact_analysis",
          "Analyse All States",
          class = "btn-success",
          style = "
          width: 100%;
          background-color: #00695C;
          color: white;
          font-weight: bold;
        "
        )
      ),
      mainPanel(
        h3(
          "State-wise Impact Analysis",
          style = "color: #00695C;"
        ),
        fluidRow(
          column(
            4,
            wellPanel(
              h4("States Analysed"),
              h2(
                textOutput("impact_state_count"),
                style = "color: #00695C;"
              )
            )
          ),
          column(
            4,
            wellPanel(
              h4("Selected Input"),
              h4(
                textOutput("impact_selected_input"),
                style = "color: #00695C;"
              )
            )
          ),
          column(
            4,
            wellPanel(
              h4("Analysis Model"),
              h4(
                "SVR",
                style = "color: #00695C;"
              )
            )
          )
        ),
        br(),
        h4("Predicted Yield Response"),
        p(
          "Each graph represents one state and shows ",
          "how predicted crop yield changes when the ",
          "selected numerical input increases."
        ),
        plotOutput(
          "state_impact_plot",
          height = "1000px"
        ),
        br(),
        h4("State-wise Impact Summary"),
        tableOutput("state_impact_table"),
        br(),
        br(),
        br(),
        wellPanel(
          h4(
            "Understanding the Results",
            style = "color: #00695C;"
          ),
          tags$ul(
            tags$li(
              tags$b("Increasing: "),
              "Predicted yield increases as the input increases."
            ),
            tags$li(
              tags$b("Decreasing: "),
              "Predicted yield decreases as the input increases."
            ),
            tags$li(
              tags$b("Fluctuating: "),
              "Predicted yield increases and decreases at different input levels."
            ),
            tags$li(
              tags$b("No significant change: "),
              "Predicted yield remains approximately constant."
            )
          ),
          p(
            "These results describe the behaviour of the trained ",
            "SVR model and do not establish real-world causation."
          )
        )
      )
    )
  )
)

# ==========================================================
# 4. SERVER
# ==========================================================

server <- function(input, output, session) {
  # ========================================================
  # NUMERICAL INPUT IMPACT ANALYSIS
  # ========================================================

  # 1. UPDATE SEASON BASED ON SELECTED CROP

  observeEvent(input$impact_crop,
    {
      available_seasons <- valid_combinations %>%
        filter(Crop == input$impact_crop) %>%
        pull(Season) %>%
        unique() %>%
        sort()

      updateSelectInput(
        session,
        "impact_season",
        choices = available_seasons,
        selected = if (length(available_seasons) > 0) {
          available_seasons[1]
        } else {
          character(0)
        }
      )
    },
    ignoreInit = FALSE
  )


  # ========================================================
  # 2. PREDICTION FUNCTION FOR SENSITIVITY ANALYSIS
  # ========================================================

  predict_impact_svr <- function(new_data) {
    # Apply the same categorical factor levels
    new_data$Crop <- factor(
      new_data$Crop,
      levels = factor_levels$Crop
    )

    new_data$Season <- factor(
      new_data$Season,
      levels = factor_levels$Season
    )

    new_data$State <- factor(
      new_data$State,
      levels = factor_levels$State
    )

    # Same one-hot encoding as model_training.r
    # Crop_Year is excluded

    X <- model.matrix(
      ~ Crop + Season + State +
        Area + Annual_Rainfall +
        Fertilizer + Pesticide,
      data = new_data
    )[, -1, drop = FALSE]

    # Add missing features
    missing_cols <- setdiff(
      feature_columns,
      colnames(X)
    )

    for (col in missing_cols) {
      X <- cbind(
        X,
        setNames(
          data.frame(rep(0, nrow(X))),
          col
        )
      )
    }

    # Remove extra features

    extra_cols <- setdiff(
      colnames(X),
      feature_columns
    )

    if (length(extra_cols) > 0) {
      X <- X[
        ,
        !colnames(X) %in% extra_cols,
        drop = FALSE
      ]
    }

    # Maintain training feature order

    X <- X[
      ,
      feature_columns,
      drop = FALSE
    ]

    # Apply training standardization

    X_scaled <- scale(
      X,
      center = x_center,
      scale = x_scale
    )

    X_scaled <- as.data.frame(X_scaled)

    # Predict log-transformed yield

    predicted_log <- predict(
      svr_model,
      newdata = X_scaled
    )

    # Convert back to original yield scale

    predicted_yield <- pmax(
      expm1(as.numeric(predicted_log)),
      0
    )

    return(predicted_yield)
  }


  # ========================================================
  # 3. ANALYSE ONE STATE
  # ========================================================

  analyse_one_state <- function(
    state_name,
    crop_name,
    season_name,
    selected_variable
  ) {
    # Get records for selected state, crop and season

    state_data <- trend_data %>%
      filter(
        State == state_name,
        Crop == crop_name,
        Season == season_name
      )

    if (nrow(state_data) == 0) {
      return(NULL)
    }

    # Numerical baseline values

    baseline <- data.frame(
      Crop = crop_name,
      Season = season_name,
      State = state_name,
      Area = median(
        state_data$Area,
        na.rm = TRUE
      ),
      Annual_Rainfall = median(
        state_data$Annual_Rainfall,
        na.rm = TRUE
      ),
      Fertilizer = median(
        state_data$Fertilizer,
        na.rm = TRUE
      ),
      Pesticide = median(
        state_data$Pesticide,
        na.rm = TRUE
      )
    )

    # Check valid numerical values

    numerical_inputs <- c(
      "Area",
      "Annual_Rainfall",
      "Fertilizer",
      "Pesticide"
    )

    if (any(!is.finite(
      as.numeric(baseline[numerical_inputs])
    ))) {
      return(NULL)
    }

    # Generate input values using observed percentiles

    input_values <- quantile(
      state_data[[selected_variable]],
      probs = seq(0.10, 0.90, by = 0.10),
      na.rm = TRUE,
      names = FALSE
    )

    input_values <- sort(
      unique(input_values[is.finite(input_values)])
    )

    if (length(input_values) == 0) {
      return(NULL)
    }

    # Create prediction scenarios

    scenarios <- baseline[
      rep(1, length(input_values)), ,
      drop = FALSE
    ]

    # Change only selected numerical input

    scenarios[[selected_variable]] <- input_values

    # Predict using trained SVR

    predicted_values <- predict_impact_svr(
      scenarios
    )

    # Return results

    data.frame(
      State = state_name,
      Crop = crop_name,
      Season = season_name,
      Variable = selected_variable,
      Input_Value = input_values,
      Predicted_Yield = predicted_values
    )
  }


  # ========================================================
  # 4. ANALYSE ALL AVAILABLE STATES
  # ========================================================

  impact_results <- eventReactive(
    input$run_impact_analysis,
    {
      req(
        input$impact_crop,
        input$impact_season,
        input$impact_variable
      )

      # Find all states having the selected
      # crop and season combination

      available_states <- valid_combinations %>%
        filter(
          Crop == input$impact_crop,
          Season == input$impact_season
        ) %>%
        pull(State) %>%
        unique() %>%
        sort()

      validate(
        need(
          length(available_states) > 0,
          "No states available for this crop and season."
        )
      )

      # Analyse each state

      state_results <- lapply(
        available_states,
        function(state_name) {
          tryCatch(
            analyse_one_state(
              state_name,
              input$impact_crop,
              input$impact_season,
              input$impact_variable
            ),
            error = function(e) {
              warning(
                paste(
                  "Analysis failed for",
                  state_name,
                  ":",
                  conditionMessage(e)
                )
              )
              NULL
            }
          )
        }
      )

      # Combine all state results

      final_results <- bind_rows(
        state_results
      )

      validate(
        need(
          nrow(final_results) > 0,
          "No valid state predictions were generated."
        )
      )

      final_results
    }
  )


  # ========================================================
  # 5. CALCULATE YIELD INCREASE / DECREASE
  # ========================================================

  impact_summary <- reactive({
    req(impact_results())

    impact_results() %>%
      group_by(
        State,
        Crop,
        Season,
        Variable
      ) %>%
      arrange(
        Input_Value,
        .by_group = TRUE
      ) %>%
      summarise(
        Initial_Yield = first(Predicted_Yield),
        Final_Yield = last(Predicted_Yield),
        Yield_Change =
          Final_Yield - Initial_Yield,
        Percentage_Change = ifelse(
          abs(Initial_Yield) > 1e-10,
          (Final_Yield - Initial_Yield) /
            abs(Initial_Yield) * 100,
          NA_real_
        ),
        Impact = {
          differences <- diff(Predicted_Yield)

          tolerance <- 1e-8

          if (all(differences >= -tolerance) &&
            any(differences > tolerance)) {
            "Increasing"
          } else if (
            all(differences <= tolerance) &&
              any(differences < -tolerance)
          ) {
            "Decreasing"
          } else if (
            all(abs(differences) <= tolerance)
          ) {
            "No significant change"
          } else {
            "Fluctuating"
          }
        },
        .groups = "drop"
      )
  })


  # ========================================================
  # 6. DISPLAY NUMBER OF STATES
  # ========================================================

  output$impact_state_count <- renderText({
    req(impact_results())

    length(
      unique(impact_results()$State)
    )
  })


  # ========================================================
  # 7. DISPLAY SELECTED INPUT
  # ========================================================

  output$impact_selected_input <- renderText({
    req(input$impact_variable)

    labels <- c(
      Area = "Area",
      Annual_Rainfall = "Rainfall",
      Fertilizer = "Fertilizer",
      Pesticide = "Pesticide"
    )

    unname(labels[input$impact_variable])
  })


  # ========================================================
  # 8. STATE-WISE IMPACT GRAPHS
  # ========================================================

  output$state_impact_plot <- renderPlot(
    {
      req(impact_results())

      plot_data <- impact_results()

      variable_labels <- c(
        Area = "Area (hectares)",
        Annual_Rainfall = "Annual Rainfall (mm)",
        Fertilizer = "Fertilizer (kg)",
        Pesticide = "Pesticide (kg)"
      )

      ggplot(
        plot_data,
        aes(
          x = Input_Value,
          y = Predicted_Yield
        )
      ) +
        geom_line(
          color = "#008577",
          linewidth = 1
        ) +
        geom_point(
          color = "#004D40",
          size = 2.5
        ) +
        facet_wrap(
          ~State,
          scales = "free",
          ncol = 3
        ) +
        labs(
          title = paste(
            "Impact of",
            variable_labels[[input$impact_variable]],
            "on Predicted Crop Yield"
          ),
          subtitle = paste(
            "Crop:",
            input$impact_crop,
            "| Season:",
            input$impact_season
          ),
          x = variable_labels[[input$impact_variable]],
          y = "Predicted Crop Yield"
        ) +
        theme_minimal(
          base_size = 12
        ) +
        theme(
          plot.title = element_text(
            color = "#00695C",
            face = "bold",
            size = 16
          ),
          plot.subtitle = element_text(
            size = 12
          ),
          strip.text = element_text(
            face = "bold",
            color = "#004D40"
          ),
          panel.grid.minor = element_blank()
        )
    },
    res = 100
  )


  # ========================================================
  # 9. DISPLAY IMPACT SUMMARY TABLE
  # ========================================================

  output$state_impact_table <- renderTable(
    {
      req(impact_summary())

      impact_summary() %>%
        select(
          State,
          Initial_Yield,
          Final_Yield,
          Yield_Change,
          Percentage_Change,
          Impact
        ) %>%
        mutate(
          Initial_Yield = round(
            Initial_Yield, 4
          ),
          Final_Yield = round(
            Final_Yield, 4
          ),
          Yield_Change = round(
            Yield_Change, 4
          ),
          Percentage_Change = round(
            Percentage_Change, 2
          )
        )
    },
    striped = TRUE,
    bordered = TRUE,
    hover = TRUE,
    rownames = FALSE,
    width = "100%"
  )


  # ========================================================
  # DATASET OVERVIEW
  # ========================================================

  output$total_rows <- renderText({
    format(
      nrow(trend_data),
      big.mark = ","
    )
  })

  output$total_columns <- renderText({
    ncol(trend_data)
  })

  output$total_crops <- renderText({
    dplyr::n_distinct(trend_data$Crop)
  })

  output$data_preview <- renderTable(
    {
      head(trend_data, 10)
    },
    striped = TRUE,
    bordered = TRUE,
    hover = TRUE,
    spacing = "s",
    width = "100%",
    rownames = FALSE
  )

  # ========================================================
  # UPDATE SEASONS BASED ON SELECTED STATE
  # ========================================================

  observeEvent(
    input$future_state,
    {
      available_seasons <- valid_combinations %>%
        filter(
          State == input$future_state
        ) %>%
        pull(Season) %>%
        unique() %>%
        sort()

      updateSelectInput(
        session,
        "future_season",
        choices = available_seasons,
        selected = if (
          length(available_seasons) > 0
        ) {
          available_seasons[1]
        } else {
          character(0)
        }
      )
    },
    ignoreInit = FALSE
  )

  # ========================================================
  # UPDATE CROPS BASED ON STATE AND SEASON
  # ========================================================

  observeEvent(
    list(
      input$future_state,
      input$future_season
    ),
    {
      req(
        input$future_state,
        input$future_season
      )

      available_crops <- valid_combinations %>%
        filter(
          State == input$future_state,
          Season == input$future_season
        ) %>%
        pull(Crop) %>%
        unique() %>%
        sort()

      updateSelectInput(
        session,
        "future_crop",
        choices = available_crops,
        selected = if (
          length(available_crops) > 0
        ) {
          available_crops[1]
        } else {
          character(0)
        }
      )
    },
    ignoreInit = FALSE
  )

  # ========================================================
  # VALIDATE SELECTED CROP-STATE-SEASON COMBINATION
  # ========================================================

  valid_selection <- reactive({
    req(
      input$future_state,
      input$future_season,
      input$future_crop
    )

    valid_combinations %>%
      filter(
        State == input$future_state,
        Season == input$future_season,
        Crop == input$future_crop
      )
  })


  # ========================================================
  # SVR CROP YIELD PREDICTION
  # ========================================================

  future_prediction <- eventReactive(
    input$predict_future,
    {
      # Validate selected combination

      selected_combination <- valid_selection()

      validate(
        need(
          nrow(selected_combination) > 0,
          "Please select a valid crop, state and season combination."
        )
      )

      # Validate numerical inputs

      rainfall <- if (
        is.null(input$future_rainfall) ||
          length(input$future_rainfall) == 0 ||
          is.na(input$future_rainfall)
      ) {
        0
      } else {
        as.numeric(input$future_rainfall)
      }

      fertilizer <- if (
        is.null(input$future_fertilizer) ||
          length(input$future_fertilizer) == 0 ||
          is.na(input$future_fertilizer)
      ) {
        0
      } else {
        as.numeric(input$future_fertilizer)
      }

      pesticide <- if (
        is.null(input$future_pesticide) ||
          length(input$future_pesticide) == 0 ||
          is.na(input$future_pesticide)
      ) {
        0
      } else {
        as.numeric(input$future_pesticide)
      }

      validate(
        need(
          is.finite(input$future_area) &&
            input$future_area > 0,
          "Area must be greater than 0 hectares."
        ),
        need(
          is.finite(rainfall) && rainfall >= 0,
          "Annual Rainfall cannot be negative."
        ),
        need(
          is.finite(fertilizer) && fertilizer >= 0,
          "Fertilizer cannot be negative."
        ),
        need(
          is.finite(pesticide) && pesticide >= 0,
          "Pesticide cannot be negative."
        )
      )

      # Create new input data

      future_input <- data.frame(
        Crop = factor(
          input$future_crop,
          levels = factor_levels$Crop
        ),
        Season = factor(
          input$future_season,
          levels = factor_levels$Season
        ),
        State = factor(
          input$future_state,
          levels = factor_levels$State
        ),
        Area = as.numeric(input$future_area),
        Annual_Rainfall = rainfall,
        Fertilizer = fertilizer,
        Pesticide = pesticide
      )

      # Check input values

      validate(
        need(
          !anyNA(future_input),
          "Invalid prediction inputs. Please check your selections."
        )
      )

      # One-hot encoding
      # Crop_Year and Production are excluded.

      future_matrix <- model.matrix(
        ~.,
        data = future_input
      )[, -1, drop = FALSE]

      # Add missing training columns

      missing_cols <- setdiff(
        feature_columns,
        colnames(future_matrix)
      )

      for (col in missing_cols) {
        future_matrix <- cbind(
          future_matrix,
          setNames(
            data.frame(0),
            col
          )
        )
      }

      # Remove extra columns

      extra_cols <- setdiff(
        colnames(future_matrix),
        feature_columns
      )

      if (length(extra_cols) > 0) {
        future_matrix <- future_matrix[
          ,
          !colnames(future_matrix) %in% extra_cols,
          drop = FALSE
        ]
      }

      # Arrange columns in training order

      future_matrix <- future_matrix[
        ,
        feature_columns,
        drop = FALSE
      ]

      # Apply training standardization

      future_scaled <- scale(
        future_matrix,
        center = x_center,
        scale = x_scale
      )

      future_scaled <- as.data.frame(
        as.matrix(future_scaled)
      )

      # Predict log-transformed yield

      predicted_log_yield <- predict(
        svr_model,
        newdata = future_scaled
      )

      # Convert back to original yield scale

      predicted_actual_yield <- expm1(
        as.numeric(predicted_log_yield)
      )

      # Prevent negative predictions

      predicted_actual_yield <- pmax(
        predicted_actual_yield,
        0
      )

      # Return only predicted yield

      list(
        predicted_yield = predicted_actual_yield,
        predicted_log_yield = as.numeric(
          predicted_log_yield
        )
      )
    }
  )


  # ========================================================
  # DISPLAY PREDICTION RESULT
  # ========================================================

  output$future_prediction_result <- renderUI({
    result <- future_prediction()

    req(result)

    div(
      class = "prediction-result",

      # Predicted Yield

      h4(
        "Predicted Crop Yield",
        style = "color: #00695C;"
      ),
      h1(
        style = "
        color: #00695C;
        font-weight: bold;
        font-size: 42px;
      ",
        paste0(
          sprintf(
            "%.4f",
            result$predicted_yield
          ),
          " tonnes/ha"
        )
      ),
      tags$hr(),

      # Selected crop details

      h4(
        paste(
          "Crop:",
          input$future_crop
        )
      ),
      p(
        paste(
          "State:",
          input$future_state
        )
      ),
      p(
        paste(
          "Season:",
          input$future_season
        )
      ),
      p(
        paste(
          "Cultivated Area:",
          format(
            input$future_area,
            big.mark = ","
          ),
          "hectares"
        )
      )
    )
  })


  # ========================================================
  # SIX-MODEL COMPARISON GRAPH
  # ========================================================

  output$comparison_plot <- renderPlot(
    {
      plot_data <- results %>%
        select(
          Model,
          MAE,
          RMSE,
          R2
        ) %>%
        pivot_longer(
          cols = c(MAE, RMSE, R2),
          names_to = "Metric",
          values_to = "Score"
        )

      # Set model order

      model_order <- c(
        "ANN",
        "Linear Regression",
        "Random Forest",
        "SVR",
        "XGBoost",
        "Gradient Boosting"
      )

      plot_data$Model <- factor(
        plot_data$Model,
        levels = model_order
      )

      # Set metric order

      plot_data$Metric <- factor(
        plot_data$Metric,
        levels = c("MAE", "RMSE", "R2"),
        labels = c("MAE", "RMSE", "R² Score")
      )

      # Grouped bar chart

      ggplot(
        plot_data,
        aes(
          x = Model,
          y = Score,
          fill = Metric
        )
      ) +
        geom_col(
          position = position_dodge(width = 0.85),
          width = 0.75
        ) +
        geom_text(
          aes(
            label = sprintf("%.4f", Score)
          ),
          position = position_dodge(width = 0.85),
          vjust = -0.35,
          size = 3.5
        ) +
        scale_fill_manual(
          values = c(
            "MAE" = "blue",
            "RMSE" = "#00FF00",
            "R² Score" = "orange"
          )
        ) +
        scale_y_continuous(
          expand = expansion(
            mult = c(0, 0.15)
          )
        ) +
        labs(
          title = "Comparison of Model Performance Metrics",
          x = "Machine Learning Algorithms",
          y = "Metric Values",
          fill = "Metrics"
        ) +
        theme_minimal(
          base_size = 13
        ) +
        theme(
          plot.title = element_text(
            color = "#00695C",
            face = "bold",
            hjust = 0.5,
            size = 16
          ),
          axis.title = element_text(
            face = "bold"
          ),
          axis.text.x = element_text(
            angle = 0,
            hjust = 0.5,
            size = 10
          ),
          legend.position = "top",
          panel.grid.minor = element_blank()
        )
    },
    res = 100
  )

  # ========================================================
  # MODEL PERFORMANCE TABLE
  # ========================================================

  output$metrics_table <- renderTable(
    {
      results %>%
        mutate(
          MAE = round(MAE, 4),
          RMSE = round(RMSE, 4),
          R2 = round(R2, 4)
        ) %>%
        rename(
          "R² Score" = R2
        )
    },
    striped = TRUE,
    bordered = TRUE,
    hover = TRUE,
    spacing = "s",
    width = "100%",
    align = "c",
    rownames = FALSE
  )

  # ========================================================
  # BEST PERFORMING MODEL
  # ========================================================

  output$best_model <- renderUI({
    best_model_name <- results$Model[
      which.min(results$RMSE)
    ]

    tags$div(
      style = "
        font-size: 20px;
        font-weight: bold;
        color: #004D40;
      ",
      best_model_name
    )
  })

  # ========================================================
  # SVR EVALUATION METRICS
  # ========================================================

  output$svr_mae <- renderText({
    sprintf(
      "%.4f",
      metrics_svr$MAE
    )
  })

  output$svr_rmse <- renderText({
    sprintf(
      "%.4f",
      metrics_svr$RMSE
    )
  })

  output$svr_r2 <- renderText({
    sprintf(
      "%.4f",
      metrics_svr$R2
    )
  })

  # ========================================================
  # SVR ACTUAL VS PREDICTED GRAPH
  # LOG-TRANSFORMED SCALE
  # ========================================================

  output$actual_predicted_plot <- renderPlot(
    {
      plot_data <- data.frame(
        Actual = as.numeric(y_test),
        Predicted = as.numeric(pred_svr)
      )

      # Remove invalid values

      plot_data <- plot_data[
        is.finite(plot_data$Actual) &
          is.finite(plot_data$Predicted), ,
        drop = FALSE
      ]

      validate(
        need(
          nrow(plot_data) > 0,
          "No valid SVR evaluation data is available."
        )
      )

      # Actual vs predicted plot

      ggplot(
        plot_data,
        aes(
          x = Actual,
          y = Predicted
        )
      ) +
        geom_point(
          aes(color = "Predicted Yield"),
          alpha = 0.5,
          size = 2
        ) +
        geom_abline(
          aes(
            slope = 1,
            intercept = 0,
            color = "Actual Yield"
          ),
          linetype = "dashed",
          linewidth = 1
        ) +
        scale_color_manual(
          name = "Legend",
          values = c(
            "Actual Yield" = "red",
            "Predicted Yield" = "darkgreen"
          ),
          breaks = c(
            "Actual Yield",
            "Predicted Yield"
          )
        ) +
        labs(
          title = "SVR: Actual vs Predicted Yield",
          subtitle = "Log-transformed yield values",
          x = "Actual Log Yield (log1p)",
          y = "Predicted Log Yield (log1p)"
        ) +
        theme_minimal(
          base_size = 15
        ) +
        theme(
          plot.title = element_text(
            color = "#00695C",
            face = "bold",
            size = 20
          ),
          plot.subtitle = element_text(
            size = 15
          ),
          axis.title = element_text(
            face = "bold",
            size = 16
          ),
          legend.position = c(0.02, 0.98),
          legend.justification = c(0, 1),
          legend.background = element_rect(
            fill = "white",
            color = "grey60"
          )
        )
    },
    res = 100
  )
}

# ==========================================================
# 5. RUN THE DASHBOARD
# ==========================================================

shinyApp(
  ui = ui,
  server = server
)
