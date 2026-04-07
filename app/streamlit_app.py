# ===== FIX IMPORT PATH =====
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# ===== IMPORTS =====
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.model import train_models
from src.evaluate import evaluate_models
from src.logger import setup_logger

# ===== LOGGER =====
logger = setup_logger()

# ===== PAGE CONFIG =====
st.set_page_config(page_title="Loan Eligibility Prediction System", layout="wide")
st.title("Loan Eligibility Prediction System")


def prepare_user_input(input_df, reference_columns, scaler):
    try:
        df = input_df.copy()

        if "Loan_ID" in df.columns:
            df = df.drop("Loan_ID", axis=1)

        df = pd.get_dummies(
            df,
            columns=[
                "Gender",
                "Married",
                "Dependents",
                "Education",
                "Self_Employed",
                "Property_Area"
            ],
            dtype=int
        )

        for col in reference_columns:
            if col not in df.columns:
                df[col] = 0

        df = df[reference_columns]
        df_scaled = scaler.transform(df)

        return df_scaled

    except Exception as e:
        logger.error(f"User input preparation failed: {e}")
        raise


try:
    logger.info("Streamlit app started")

    # ===== LOAD RAW DATA =====
    raw_df = load_data("data/credit.csv")

    # ===== PREPROCESS =====
    cleaned_df, X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = preprocess_data(raw_df)

    # ===== TRAIN MODELS =====
    models = train_models(X_train_scaled, y_train)

    # ===== EVALUATE MODELS =====
    results_df = evaluate_models(models, X_test_scaled, y_test, X_train_scaled, y_train)

    # ===== BEST MODEL =====
    best_row = results_df.sort_values(by="Accuracy", ascending=False).iloc[0]
    best_model_name = best_row["Model"]
    best_model = models[best_model_name]

    # ===== TABS =====
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "EDA",
        "Missing Analysis",
        "Model Comparison",
        "Cross Validation",
        "Prediction"
    ])

    # ==========================================================
    # TAB 1: EDA
    # ==========================================================
    with tab1:
        st.subheader("Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", raw_df.shape[0])
        c2.metric("Columns", raw_df.shape[1])
        c3.metric("Numerical Columns", len(raw_df.select_dtypes(include=["int64", "float64"]).columns))
        c4.metric("Categorical Columns", len(raw_df.select_dtypes(include=["object"]).columns))

        st.subheader("Attributes")
        attr_cols = st.columns(len(raw_df.columns))
        for i, col in enumerate(raw_df.columns):
            attr_cols[i].write(f"**{col}**")

        st.subheader("Dataset Preview")
        st.dataframe(raw_df.head())

        st.subheader("Descriptive Statistics")
        desc_option = st.radio(
            "Choose statistics view",
            ["Numerical Attributes", "Categorical Attributes"],
            horizontal=True
        )

        if desc_option == "Numerical Attributes":
            st.dataframe(raw_df.describe())
        else:
            st.dataframe(raw_df.describe(include=["object"]))

        st.subheader("Loan Approval Distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.countplot(x="Loan_Approved", data=raw_df, ax=ax1)
        ax1.set_title("Loan Approval Status")
        ax1.set_xlabel("Loan Approved")
        ax1.set_ylabel("Count")
        st.pyplot(fig1)

        st.subheader("Distribution of Key Numerical Features")
        num_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]

        col_a, col_b = st.columns(2)

        if "ApplicantIncome" in raw_df.columns:
            fig2, ax2 = plt.subplots(figsize=(6, 4))
            sns.histplot(raw_df["ApplicantIncome"], kde=True, ax=ax2)
            ax2.set_title("Applicant Income Distribution")
            col_a.pyplot(fig2)

        if "CoapplicantIncome" in raw_df.columns:
            fig3, ax3 = plt.subplots(figsize=(6, 4))
            sns.histplot(raw_df["CoapplicantIncome"], kde=True, ax=ax3)
            ax3.set_title("Coapplicant Income Distribution")
            col_b.pyplot(fig3)

        if "LoanAmount" in raw_df.columns:
            fig4, ax4 = plt.subplots(figsize=(6, 4))
            sns.histplot(raw_df["LoanAmount"].dropna(), kde=True, ax=ax4)
            ax4.set_title("Loan Amount Distribution")
            st.pyplot(fig4)

        st.subheader("Categorical Analysis")
        cat_col1, cat_col2 = st.columns(2)

        if "Gender" in raw_df.columns:
            fig5, ax5 = plt.subplots(figsize=(6, 4))
            raw_df["Gender"].value_counts(dropna=False).plot(kind="bar", ax=ax5)
            ax5.set_title("Gender Distribution")
            ax5.set_xlabel("Gender")
            ax5.set_ylabel("Count")
            cat_col1.pyplot(fig5)

        if "Property_Area" in raw_df.columns:
            fig6, ax6 = plt.subplots(figsize=(6, 4))
            raw_df["Property_Area"].value_counts(dropna=False).plot(kind="bar", ax=ax6)
            ax6.set_title("Property Area Distribution")
            ax6.set_xlabel("Property Area")
            ax6.set_ylabel("Count")
            cat_col2.pyplot(fig6)

        st.subheader("Correlation Analysis")

        corr_df = raw_df.copy()

        # Convert notebook-relevant columns to numeric for correlation
        for col in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]:
            if col in corr_df.columns:
                corr_df[col] = pd.to_numeric(corr_df[col], errors="coerce")

        corr_features = [
            col for col in [
                "ApplicantIncome",
                "CoapplicantIncome",
                "LoanAmount",
                "Loan_Amount_Term",
                "Credit_History"
            ] if col in corr_df.columns
        ]

        corr_matrix = corr_df[corr_features].corr()

        fig7, ax7 = plt.subplots(figsize=(8, 5))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            linewidths=0.5,
            ax=ax7
        )
        ax7.set_title("Correlation Heatmap")
        st.pyplot(fig7)

    # ==========================================================
    # TAB 2: MISSING ANALYSIS
    # ==========================================================
    with tab2:
        st.subheader("Missing Value Analysis")

        missing_df = raw_df.isnull().sum().reset_index()
        missing_df.columns = ["Attribute", "Missing Values"]
        missing_df["Missing Percentage"] = (missing_df["Missing Values"] / len(raw_df) * 100).round(2)

        st.dataframe(missing_df)

        missing_nonzero = missing_df[missing_df["Missing Values"] > 0]

        if not missing_nonzero.empty:
            fig8, ax8 = plt.subplots(figsize=(8, 4))
            sns.barplot(data=missing_nonzero, x="Missing Values", y="Attribute", ax=ax8)
            ax8.set_title("Missing Values by Attribute")
            st.pyplot(fig8)

            st.subheader("Missing Value Handling Used in Notebook")
            st.write("- Gender filled with 'Male'")
            st.write("- Married filled with mode")
            st.write("- Dependents filled with mode")
            st.write("- Self_Employed filled with mode")
            st.write("- Loan_Amount_Term filled with mode")
            st.write("- Credit_History filled with mode")
            st.write("- LoanAmount filled with median")
        else:
            st.success("No missing values found.")

    # ==========================================================
    # TAB 3: MODEL COMPARISON
    # ==========================================================
    with tab3:
        st.subheader("Train-Test Split Summary")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Training Rows", len(X_train))
        m2.metric("Testing Rows", len(X_test))
        m3.metric("Training Target Rows", len(y_train))
        m4.metric("Testing Target Rows", len(y_test))

        st.subheader("Performance of All Three Models")
        st.dataframe(results_df[[
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ]])

        fig9, ax9 = plt.subplots(figsize=(8, 4))
        sns.barplot(data=results_df, x="Model", y="Accuracy", ax=ax9)
        ax9.set_title("Accuracy Comparison Across Models")
        st.pyplot(fig9)

        st.subheader("Confusion Matrix")

        for _, row in results_df.iterrows():
            st.markdown(f"**{row['Model']}**")
            cm = row["Confusion Matrix"]

            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("Actual")
            ax_cm.set_title(f"Confusion Matrix - {row['Model']}")
            st.pyplot(fig_cm)

        st.success(f"Best Model: {best_model_name} with Accuracy = {best_row['Accuracy']:.4f}")

    # ==========================================================
    # TAB 4: CROSS VALIDATION
    # ==========================================================
    with tab4:
        st.subheader("Cross Fold Validation Results")

        st.dataframe(results_df[[
            "Model",
            "CV Mean Accuracy",
            "CV Std"
        ]])

        fig10, ax10 = plt.subplots(figsize=(8, 4))
        sns.barplot(data=results_df, x="Model", y="CV Mean Accuracy", ax=ax10)
        ax10.set_title("Cross Validation Mean Accuracy")
        st.pyplot(fig10)

    # ==========================================================
    # TAB 5: PREDICTION
    # ==========================================================
    with tab5:
        st.subheader("Loan Eligibility Prediction")

        st.write("Enter the applicant information below.")

        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            married = st.selectbox("Married", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])

        with c2:
            self_employed = st.selectbox("Self Employed", ["Yes", "No"])
            applicant_income = st.number_input("Applicant Income", min_value=0.0, value=5000.0)
            coapplicant_income = st.number_input("Coapplicant Income", min_value=0.0, value=0.0)
            loan_amount = st.number_input("Loan Amount", min_value=0.0, value=150.0)

        with c3:
            loan_amount_term = st.number_input("Loan Amount Term", min_value=0.0, value=360.0)
            credit_history = st.selectbox("Credit History", [1.0, 0.0])
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])
            model_choice = st.selectbox("Choose Model", list(models.keys()), index=list(models.keys()).index(best_model_name))

        if st.button("Predict Loan Status"):
            try:
                user_input = pd.DataFrame([{
                    "Loan_ID": "LP_NEW",
                    "Gender": gender,
                    "Married": married,
                    "Dependents": dependents,
                    "Education": education,
                    "Self_Employed": self_employed,
                    "ApplicantIncome": applicant_income,
                    "CoapplicantIncome": coapplicant_income,
                    "LoanAmount": loan_amount,
                    "Loan_Amount_Term": loan_amount_term,
                    "Credit_History": credit_history,
                    "Property_Area": property_area
                }])

                processed_input = prepare_user_input(user_input, X_train.columns, scaler)
                selected_model = models[model_choice]
                prediction = selected_model.predict(processed_input)[0]

                if hasattr(selected_model, "predict_proba"):
                    probability = selected_model.predict_proba(processed_input)[0][1]
                    st.info(f"Approval Probability: {probability:.4f}")

                if prediction == 1:
                    st.success("Prediction Result: Loan Approved")
                else:
                    st.error("Prediction Result: Loan Not Approved")

            except Exception as pred_error:
                logger.error(f"Prediction failed: {pred_error}")
                st.error(f"Prediction failed: {pred_error}")

    logger.info("Streamlit app executed successfully")

except FileNotFoundError:
    logger.error("Dataset file not found")
    st.error("Dataset file not found. Please check data/credit.csv")

except Exception as e:
    logger.error(f"Streamlit app failed: {e}")
    st.error(f"Application Error: {e}")