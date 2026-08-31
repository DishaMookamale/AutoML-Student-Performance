import streamlit as st
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.model_selection import train_test_split, GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AutoML Student Performance",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# TITLE
# ============================================================

st.title("🤖 AutoML & Student Performance Prediction")

st.markdown(
    """
    ### 📊 Automated Machine Learning Application

    Upload a student performance dataset, compare machine learning
    models, optimize the best model, and predict student results.
    """
)

st.divider()


# ============================================================
# CSV UPLOAD
# ============================================================

st.write("📂 Upload your CSV dataset to begin.")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# ============================================================
# MAIN APPLICATION
# ============================================================

if uploaded_file is not None:

    st.info(
        "📌 This application performs data preprocessing, "
        "model comparison, hyperparameter optimization, "
        "feature importance analysis, and student result prediction."
    )

    # ========================================================
    # READ DATASET
    # ========================================================

    try:
        df = pd.read_csv(uploaded_file)

    except Exception as e:

        st.error(
            f"Could not read the CSV file: {e}"
        )

        st.stop()


    # ========================================================
    # SUCCESS MESSAGE
    # ========================================================

    st.success(
        "Dataset uploaded successfully!"
    )


    # ========================================================
    # DATASET PREVIEW
    # ========================================================

    st.subheader("📊 Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )


    # ========================================================
    # DATASET INFORMATION
    # ========================================================

    st.subheader("📋 Dataset Information")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Number of Rows",
            df.shape[0]
        )

    with col2:

        st.metric(
            "Number of Columns",
            df.shape[1]
        )

    with col3:

        st.metric(
            "Duplicate Rows",
            df.duplicated().sum()
        )


    # ========================================================
    # CHECK DATASET
    # ========================================================

    if df.shape[0] < 10:

        st.warning(
            "The dataset contains very few rows. "
            "More data is recommended for reliable ML results."
        )


    if df.shape[1] < 2:

        st.error(
            "The dataset must contain at least "
            "one feature column and one target column."
        )

        st.stop()


    # ========================================================
    # TARGET COLUMN SELECTION
    # ========================================================

    st.subheader("🎯 Select Target Column")

    st.write(
        "Choose the column you want the machine learning "
        "model to predict."
    )


    # Automatically select Result if available

    if "Result" in df.columns:

        default_index = df.columns.tolist().index(
            "Result"
        )

    else:

        default_index = len(df.columns) - 1


    target_column = st.selectbox(
        "Target column:",
        df.columns.tolist(),
        index=default_index
    )


    st.success(
        f"Selected target: {target_column}"
    )


    # ========================================================
    # MISSING VALUES
    # ========================================================

    st.subheader("🔍 Missing Values")

    missing_values = df.isnull().sum()

    missing_df = pd.DataFrame({

        "Column": missing_values.index,

        "Missing Values": missing_values.values
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )


    # ========================================================
    # FEATURES AND TARGET
    # ========================================================

    X = df.drop(
        columns=[target_column]
    )

    y = df[target_column]


    # Remove rows where target is missing

    valid_target_rows = y.notna()

    X = X.loc[
        valid_target_rows
    ].reset_index(drop=True)

    y = y.loc[
        valid_target_rows
    ].reset_index(drop=True)


    # ========================================================
    # FEATURES
    # ========================================================

    st.subheader("🔹 Features (X)")

    st.write(
        X.columns.tolist()
    )


    # ========================================================
    # TARGET
    # ========================================================

    st.subheader("🎯 Target (y)")

    st.write(
        target_column
    )


    # ========================================================
    # TARGET CHECK
    # ========================================================

    if y.nunique() < 2:

        st.error(
            "The target column must contain at least "
            "two different classes."
        )

        st.stop()


    # ========================================================
    # TARGET DISTRIBUTION
    # ========================================================

    st.subheader("📊 Target Distribution")

    target_counts = y.value_counts()

    st.dataframe(
        target_counts.rename("Count"),
        use_container_width=True
    )

    st.bar_chart(
        target_counts
    )


    # ========================================================
    # NUMERICAL FEATURES
    # ========================================================

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()


    st.subheader("🔢 Numerical Features")

    if numerical_columns:

        st.write(
            numerical_columns
        )

    else:

        st.write(
            "No numerical features found."
        )


    # ========================================================
    # CATEGORICAL FEATURES
    # ========================================================

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()


    st.subheader("🔤 Categorical Features")

    if categorical_columns:

        st.write(
            categorical_columns
        )

    else:

        st.write(
            "No categorical features found."
        )


    # ========================================================
    # PREPROCESSING
    # ========================================================

    numerical_pipeline = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )
        ]
    )


    categorical_pipeline = Pipeline(
        steps=[

            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),

            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )


    transformers = []


    if numerical_columns:

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            )
        )


    if categorical_columns:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )


    preprocessor = ColumnTransformer(
        transformers=transformers
    )


    # ========================================================
    # PREPROCESS DATA
    # ========================================================

    try:

        X_processed = preprocessor.fit_transform(
            X
        )

    except Exception as e:

        st.error(
            f"Preprocessing error: {e}"
        )

        st.stop()


    st.subheader("✅ Preprocessing Complete")

    st.write(
        "Categorical features have been automatically "
        "converted into numerical features and missing "
        "values have been handled."
    )

    st.write(
        "Processed data shape:",
        X_processed.shape
    )


    # ========================================================
    # TRAIN TEST SPLIT
    # ========================================================

    # We do NOT use stratify here because small datasets
    # can contain classes with only one sample.

    X_train, X_test, y_train, y_test = train_test_split(

        X_processed,

        y,

        test_size=0.20,

        random_state=42
    )


    st.subheader("📚 Train-Test Split")

    st.write(
        "Training rows:",
        X_train.shape[0]
    )

    st.write(
        "Testing rows:",
        X_test.shape[0]
    )


    # ========================================================
    # AUTOML MODEL COMPARISON
    # ========================================================

    st.subheader(
        "🤖 AutoML Model Comparison"
    )


    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

        "K-Nearest Neighbors":
            KNeighborsClassifier(
                n_neighbors=5
            )
    }


    # ========================================================
    # TRAIN MODELS
    # ========================================================

    results = []

    trained_models = {}

    predictions = {}


    for model_name, model in models.items():

        try:

            model.fit(
                X_train,
                y_train
            )


            y_pred = model.predict(
                X_test
            )


            accuracy = accuracy_score(
                y_test,
                y_pred
            )


            results.append({

                "Model": model_name,

                "Accuracy": accuracy * 100

            })


            trained_models[
                model_name
            ] = model


            predictions[
                model_name
            ] = y_pred


        except Exception as e:

            st.warning(
                f"{model_name} could not be trained: {e}"
            )


    # ========================================================
    # CHECK MODELS
    # ========================================================

    if len(results) == 0:

        st.error(
            "No machine learning model could be trained."
        )

        st.stop()


    # ========================================================
    # MODEL COMPARISON TABLE
    # ========================================================

    results_df = pd.DataFrame(
        results
    )


    results_df["Accuracy"] = (
        results_df["Accuracy"].round(2)
    )


    st.subheader(
        "📊 Model Comparison"
    )


    st.dataframe(
        results_df,
        use_container_width=True
    )


    # ========================================================
    # MODEL ACCURACY CHART
    # ========================================================

    st.subheader(
        "📈 Model Accuracy Comparison"
    )


    chart_df = results_df.set_index(
        "Model"
    )


    st.bar_chart(
        chart_df["Accuracy"]
    )


    # ========================================================
    # BEST MODEL
    # ========================================================

    best_index = results_df[
        "Accuracy"
    ].idxmax()


    best_model_name = results_df.loc[
        best_index,
        "Model"
    ]


    best_accuracy = results_df.loc[
        best_index,
        "Accuracy"
    ]


    st.subheader(
        "🏆 Best Model"
    )


    st.success(
        f"{best_model_name} achieved "
        f"{best_accuracy:.2f}% accuracy."
    )


    # ========================================================
    # BEST MODEL PREDICTIONS
    # ========================================================

    best_predictions = predictions[
        best_model_name
    ]


    # ========================================================
    # CONFUSION MATRIX
    # ========================================================

    st.subheader(
        "📊 Confusion Matrix - Best Model"
    )


    cm_labels = sorted(
        set(y_test) |
        set(best_predictions),
        key=lambda x: str(x)
    )


    cm = confusion_matrix(
        y_test,
        best_predictions,
        labels=cm_labels
    )


    cm_df = pd.DataFrame(

        cm,

        index=[
            f"Actual {label}"
            for label in cm_labels
        ],

        columns=[
            f"Predicted {label}"
            for label in cm_labels
        ]
    )


    st.dataframe(
        cm_df,
        use_container_width=True
    )


    # ========================================================
    # CLASSIFICATION REPORT
    # ========================================================

    st.subheader(
        "📋 Classification Report - Best Model"
    )


    report = classification_report(

        y_test,

        best_predictions,

        output_dict=True,

        zero_division=0
    )


    report_df = pd.DataFrame(
        report
    ).transpose()


    st.dataframe(
        report_df,
        use_container_width=True
    )


    # ========================================================
    # HYPERPARAMETER OPTIMIZATION
    # ========================================================

    st.subheader(
        "🔧 Hyperparameter Optimization"
    )


    st.write(
        "Optimizing the Decision Tree using GridSearchCV."
    )


    # ========================================================
    # DECISION TREE GRID
    # ========================================================

    dt_model = DecisionTreeClassifier(
        random_state=42
    )


    param_grid = {

        "max_depth": [
            2,
            3,
            5,
            10,
            None
        ],

        "min_samples_split": [
            2,
            5,
            10
        ],

        "min_samples_leaf": [
            1,
            2,
            4
        ]
    }


    # ========================================================
    # GRID SEARCH
    # ========================================================

    # Determine a safe CV value.

    class_counts = y_train.value_counts()

    minimum_class_count = class_counts.min()


    if minimum_class_count >= 2:

        cv_value = min(
            5,
            int(minimum_class_count)
        )

    else:

        cv_value = 2


    if len(y_train) >= cv_value:

        try:

            grid_search = GridSearchCV(

                estimator=dt_model,

                param_grid=param_grid,

                cv=cv_value,

                scoring="accuracy",

                n_jobs=-1
            )


            grid_search.fit(
                X_train,
                y_train
            )


            optimized_model = (
                grid_search.best_estimator_
            )


            best_cv_score = (
                grid_search.best_score_
            )


            # ================================================
            # BEST PARAMETERS
            # ================================================

            st.subheader(
                "🏆 Best Parameters"
            )


            st.json(
                grid_search.best_params_
            )


            # ================================================
            # CV ACCURACY
            # ================================================

            st.metric(

                "Best Cross-Validation Accuracy",

                f"{best_cv_score * 100:.2f}%"
            )


            # ================================================
            # OPTIMIZED PREDICTION
            # ================================================

            optimized_predictions = (
                optimized_model.predict(
                    X_test
                )
            )


            optimized_accuracy = (
                accuracy_score(
                    y_test,
                    optimized_predictions
                )
            )


            st.metric(

                "Optimized Model Test Accuracy",

                f"{optimized_accuracy * 100:.2f}%"
            )


            # ================================================
            # BEFORE VS AFTER
            # ================================================

            st.subheader(
                "📈 Before vs After Optimization"
            )


            comparison_df = pd.DataFrame({

                "Model": [

                    "Original Decision Tree",

                    "Optimized Decision Tree"

                ],

                "Test Accuracy": [

                    results_df.loc[
                        results_df["Model"]
                        == "Decision Tree",
                        "Accuracy"
                    ].iloc[0],

                    optimized_accuracy * 100

                ]
            })


            st.dataframe(
                comparison_df,
                use_container_width=True
            )


            st.bar_chart(
                comparison_df.set_index(
                    "Model"
                )["Test Accuracy"]
            )


            # ================================================
            # FEATURE IMPORTANCE
            # ================================================

            st.subheader(
                "🌳 Feature Importance"
            )


            feature_names = (
                preprocessor
                .get_feature_names_out()
            )


            importance = (
                optimized_model
                .feature_importances_
            )


            feature_importance_df = pd.DataFrame({

                "Feature": feature_names,

                "Importance": importance

            })


            feature_importance_df = (
                feature_importance_df
                .sort_values(
                    by="Importance",
                    ascending=False
                )
            )


            st.dataframe(
                feature_importance_df,
                use_container_width=True
            )


            st.bar_chart(

                feature_importance_df
                .set_index("Feature")[
                    "Importance"
                ]
            )


            if (
                optimized_accuracy
                >=
                results_df.loc[
                    results_df["Model"]
                    == "Decision Tree",
                    "Accuracy"
                ].iloc[0] / 100
            ):

                st.success(
                    "🎉 Hyperparameter optimization "
                    "improved or maintained the Decision Tree "
                    "performance!"
                )

            else:

                st.info(
                    "The original Decision Tree performed "
                    "better on this test set."
                )


        except Exception as e:

            st.warning(
                f"Hyperparameter optimization could "
                f"not be completed: {e}"
            )

            # Use the normal Decision Tree
            # as a fallback.

            optimized_model = trained_models[
                "Decision Tree"
            ]

            best_cv_score = None

            optimized_predictions = (
                optimized_model.predict(
                    X_test
                )
            )

            optimized_accuracy = (
                accuracy_score(
                    y_test,
                    optimized_predictions
                )
            )


    else:

        st.warning(
            "Not enough training data for "
            "hyperparameter optimization."
        )

        optimized_model = trained_models[
            "Decision Tree"
        ]

        best_cv_score = None

        optimized_predictions = (
            optimized_model.predict(
                X_test
            )
        )

        optimized_accuracy = (
            accuracy_score(
                y_test,
                optimized_predictions
            )
        )


    # ========================================================
    # STUDENT PREDICTION INTERFACE
    # ========================================================

    st.divider()

    st.subheader(
        "🎯 Predict Student Result"
    )


    st.write(
        "Enter a student's information below "
        "to predict the result."
    )


    # ========================================================
    # CHECK REQUIRED COLUMNS
    # ========================================================

    required_columns = [

        "Age",
        "Gender",
        "Study_hours",
        "Attendance",
        "Previous_marks",
        "Sleep_Hours",
        "Internet_access",
        "Extracurricular"
    ]


    if all(
        column in df.columns
        for column in required_columns
    ):

        # ================================================
        # INPUT LAYOUT
        # ================================================

        col1, col2 = st.columns(2)


        with col1:

            age = st.number_input(

                "Age",

                min_value=1,

                max_value=100,

                value=20
            )


            gender_options = (
                df["Gender"]
                .dropna()
                .unique()
                .tolist()
            )


            gender = st.selectbox(

                "Gender",

                gender_options
            )


            study_hours = st.number_input(

                "Study Hours",

                min_value=0.0,

                max_value=24.0,

                value=5.0,

                step=0.5
            )


            attendance = st.number_input(

                "Attendance (%)",

                min_value=0.0,

                max_value=100.0,

                value=75.0,

                step=1.0
            )


        with col2:

            previous_marks = st.number_input(

                "Previous Marks",

                min_value=0.0,

                max_value=100.0,

                value=60.0,

                step=1.0
            )


            sleep_hours = st.number_input(

                "Sleep Hours",

                min_value=0.0,

                max_value=24.0,

                value=7.0,

                step=0.5
            )


            internet_options = (
                df["Internet_access"]
                .dropna()
                .unique()
                .tolist()
            )


            internet_access = st.selectbox(

                "Internet Access",

                internet_options
            )


            extracurricular_options = (
                df["Extracurricular"]
                .dropna()
                .unique()
                .tolist()
            )


            extracurricular = st.selectbox(

                "Extracurricular",

                extracurricular_options
            )


        # ================================================
        # PREDICTION BUTTON
        # ================================================

        if st.button(
            "🔮 Predict Result",
            use_container_width=True
        ):

            input_data = pd.DataFrame({

                "Age": [age],

                "Gender": [gender],

                "Study_hours": [study_hours],

                "Attendance": [attendance],

                "Previous_marks": [previous_marks],

                "Sleep_Hours": [sleep_hours],

                "Internet_access": [
                    internet_access
                ],

                "Extracurricular": [
                    extracurricular
                ]
            })


            try:

                # Preprocess new student

                input_processed = (
                    preprocessor.transform(
                        input_data
                    )
                )


                # Prediction

                prediction = (
                    optimized_model.predict(
                        input_processed
                    )[0]
                )


                # ========================================
                # DISPLAY RESULT
                # ========================================

                st.subheader(
                    "🔮 Prediction Result"
                )


                if str(prediction).lower() == "pass":

                    st.success(
                        f"🎉 Predicted Student Result: "
                        f"**{prediction}**"
                    )

                elif str(prediction).lower() == "fail":

                    st.error(
                        f"📚 Predicted Student Result: "
                        f"**{prediction}**"
                    )

                else:

                    st.info(
                        f"Predicted Student Result: "
                        f"**{prediction}**"
                    )


            except Exception as e:

                st.error(
                    f"Prediction error: {e}"
                )

    else:

        st.warning(
            "Prediction interface requires these columns: "
            + ", ".join(required_columns)
        )


    # ========================================================
    # DOWNLOAD MODEL RESULTS
    # ========================================================

    st.divider()

    st.subheader(
        "📥 Download Model Results"
    )


    download_df = results_df.copy()


    download_df["Best Model"] = (
        best_model_name
    )


    if best_cv_score is not None:

        download_df[
            "Cross Validation Accuracy"
        ] = (
            best_cv_score * 100
        )

    else:

        download_df[
            "Cross Validation Accuracy"
        ] = "Not available"


    download_df[
        "Optimized Test Accuracy"
    ] = (
        optimized_accuracy * 100
    )


    # Only show optimized parameters
    # if GridSearchCV was successful.

    try:

        download_df[
            "Best Parameters"
        ] = str(
            grid_search.best_params_
        )

    except:

        download_df[
            "Best Parameters"
        ] = "Not available"


    csv_data = download_df.to_csv(
        index=False
    )


    st.download_button(

        label="📥 Download Results as CSV",

        data=csv_data,

        file_name="automl_results.csv",

        mime="text/csv",

        use_container_width=True
    )


    # ========================================================
    # FINAL MESSAGE
    # ========================================================

    st.divider()

    st.success(
        "🎉 AutoML and Hyperparameter Optimization "
        "completed successfully!"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🤖 AutoML Student Performance Prediction | "
    "Built with Python, Scikit-learn and Streamlit"
)