# Loan Eligibility Prediction Model

## Project Overview
This project predicts whether a loan applicant will be approved or denied using machine learning classification models. The dataset contains 614 records and 13 variables.

## Project Objectives
- Perform exploratory data analysis
- Handle missing values
- Prepare and preprocess the data
- Train classification models
- Evaluate models using multiple metrics
- Compare model performance
- Build a Streamlit application
- Publish the project to GitHub

## Models Used
- Logistic Regression
- Decision Tree
- Random Forest

## Features Implemented
- Modular Python code in the src folder
- Logging using Python logging module
- Error handling with try-except blocks
- EDA charts and missing value analysis
- Train-test split
- Scaling and encoding
- Cross-validation
- Streamlit application

## Project Structure
- `src/` contains all reusable modules
- `app/` contains Streamlit app
- `data/` contains dataset
- `outputs/` contains saved results
- `models/` contains saved best model
- `logs/` contains execution logs

## How to Run

pip install -r requirements.txt
python main.py
python -m streamlit run app/streamlit_app.py