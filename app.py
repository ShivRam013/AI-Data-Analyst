
import io
import hashlib

import pandas as pd
import streamlit as st

from ai.agent import analyze_question
from data_analysis.profiler import profile_dataset

from data_analysis.cleaner import (
    generate_cleaning_report,
    remove_duplicates,
    handle_missing_values,
    convert_data_type,
    handle_outliers,
    standardize_categories,
    remove_columns,
    standardize_text
)

from data_analysis.visualization import (
    show_numeric_distribution,
    show_categorical_distribution,
    show_correlation_heatmap,
    show_outlier_visualization
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Data Analyst")

st.write(
    "Upload your dataset, explore it, clean it, "
    "and analyze it using AI."
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def show_dataset_preview(df):
    """Display a preview of the dataset."""

    st.dataframe(
        df.head(20),
        use_container_width=True,
        hide_index=True
    )


def update_cleaned_dataset(result, success_message):
    """Update the working dataset after a cleaning operation."""

    if "error" in result:
        st.error(result["error"])
        return False

    st.session_state.cleaned_df = result["cleaned_df"].copy()

    st.success(success_message)

    return True


def show_cleaning_report(before_df, after_df):
    """Display a basic cleaning report."""

    report = generate_cleaning_report(
        before_df,
        after_df,
        "cleaning_operation"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows Before", report["rows_before"])
    col2.metric("Rows After", report["rows_after"])
    col3.metric("Columns Before", report["columns_before"])


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "original_df" not in st.session_state:
    st.session_state.original_df = None

if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None

if "file_signature" not in st.session_state:
    st.session_state.file_signature = None


# --------------------------------------------------
# DATASET UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file:

    try:
        file_bytes = uploaded_file.getvalue()

        file_signature = hashlib.md5(file_bytes).hexdigest()

        # Load only when a new file is uploaded
        if file_signature != st.session_state.file_signature:

            if uploaded_file.name.lower().endswith(".csv"):

                try:
                    loaded_df = pd.read_csv(
                        io.BytesIO(file_bytes),
                        encoding="utf-8"
                    )

                except UnicodeDecodeError:
                    loaded_df = pd.read_csv(
                        io.BytesIO(file_bytes),
                        encoding="latin-1"
                    )

            else:
                loaded_df = pd.read_excel(
                    io.BytesIO(file_bytes)
                )

            if loaded_df.empty:
                st.warning("The uploaded dataset is empty.")

                st.session_state.original_df = None
                st.session_state.cleaned_df = None
                st.session_state.file_signature = None

            else:
                st.session_state.original_df = loaded_df.copy()
                st.session_state.cleaned_df = loaded_df.copy()
                st.session_state.file_signature = file_signature

                st.success("Dataset loaded successfully!")

    except Exception as e:
        st.error(f"Error loading dataset: {e}")


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

if st.session_state.cleaned_df is not None:

    df = st.session_state.cleaned_df

    # --------------------------------------------------
    # 1. VIEW DATA
    # --------------------------------------------------

    st.divider()
    st.header("1. View Your Data")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rows", f"{len(df):,}")
    col2.metric("Total Columns", f"{len(df.columns):,}")

    memory_usage = df.memory_usage(deep=True).sum() / 1024

    col3.metric("Memory Usage", f"{memory_usage:.2f} KB")

    preview_rows = st.selectbox(
        "Select number of rows to preview",
        [5, 10, 20, 50, 100],
        index=1
    )

    tab1, tab2, tab3 = st.tabs([
        "Dataset Preview",
        "Column Information",
        "Data Quality"
    ])

    with tab1:

        st.subheader("Dataset Records")

        st.dataframe(
            df.head(preview_rows),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            f"Showing {min(preview_rows, len(df)):,} "
            f"of {len(df):,} rows."
        )

    with tab2:

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null Values": df.notna().sum().values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True,
            hide_index=True
        )

    with tab3:

        profile = profile_dataset(df)

        col1, col2, col3 = st.columns(3)

        col1.metric("Duplicate Rows", profile["duplicates"])

        col2.metric(
            "Missing Values",
            int(df.isna().sum().sum())
        )

        col3.metric(
            "Complete Rows",
            int(df.notna().all(axis=1).sum())
        )

        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isna().sum().values,
            "Missing Percentage": (
                df.isna().mean().values * 100
            ).round(2)
        })

        st.subheader("Missing Values by Column")

        st.dataframe(
            missing_df,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------
    # 2. UNDERSTAND DATA
    # --------------------------------------------------

    st.divider()
    st.header("2. Understand Your Data")

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )

    st.subheader("Data Visualizations")

    visual_tabs = st.tabs([
        "Numerical Distribution",
        "Categorical Distribution",
        "Correlation Heatmap",
        "Outlier Detection"
    ])

    with visual_tabs[0]:
        show_numeric_distribution(df)

    with visual_tabs[1]:
        show_categorical_distribution(df)

    with visual_tabs[2]:
        show_correlation_heatmap(df)

    with visual_tabs[3]:
        show_outlier_visualization(df)

    # --------------------------------------------------
    # 3. CLEAN DATA
    # --------------------------------------------------

    st.divider()
    st.header("3. Clean Your Data")

    # ----------------------------------------------
    # REMOVE DUPLICATES
    # ----------------------------------------------

    with st.expander("Remove Duplicate Records"):

        keep_option = st.selectbox(
            "Which duplicate record should be kept?",
            ["first", "last", "False"],
            format_func=lambda x: {
                "first": "Keep first occurrence",
                "last": "Keep last occurrence",
                "False": "Remove all duplicate occurrences"
            }[x],
            key="duplicate_option"
        )

        if st.button("Remove Duplicates"):

            current_df = st.session_state.cleaned_df.copy()

            keep_value = (
                False if keep_option == "False"
                else keep_option
            )

            result = remove_duplicates(
                current_df,
                keep=keep_value
            )

            if "error" in result:
                st.error(result["error"])

            else:
                new_df = result["cleaned_df"]

                st.session_state.cleaned_df = new_df.copy()

                st.success("Duplicates removed successfully!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Rows Before", len(current_df))
                col2.metric("Rows After", len(new_df))
                col3.metric(
                    "Duplicates Removed",
                    len(current_df) - len(new_df)
                )

                show_dataset_preview(new_df)

    # ----------------------------------------------
    # HANDLE MISSING VALUES
    # ----------------------------------------------

    with st.expander("Handle Missing Values"):

        operation_options = {
            "Detect Missing Values": "detect",
            "Drop Missing Rows": "drop",
            "Fill with Custom Value": "fill",
            "Fill with Mean": "mean",
            "Fill with Median": "median",
            "Fill with Mode": "mode"
        }

        selected_operation = st.selectbox(
            "Choose an operation",
            list(operation_options.keys()),
            key="missing_operation"
        )

        current_df = st.session_state.cleaned_df

        column_options = ["All Columns"] + current_df.columns.tolist()

        selected_column = st.selectbox(
            "Select column",
            column_options,
            key="missing_column"
        )

        missing_column = (
            None if selected_column == "All Columns"
            else selected_column
        )

        fill_value = None

        if selected_operation == "Fill with Custom Value":

            fill_value = st.text_input(
                "Enter value to fill missing entries",
                key="missing_fill_value"
            )

        if st.button("Apply Missing Value Operation"):

            current_df = st.session_state.cleaned_df.copy()

            operation = operation_options[selected_operation]

            if operation == "detect":

                result = handle_missing_values(
                    current_df,
                    operation="detect"
                )

                if "error" in result:
                    st.error(result["error"])

                else:
                    missing_df = pd.DataFrame(
                        list(result["missing_values"].items()),
                        columns=["Column", "Missing Values"]
                    )

                    st.dataframe(
                        missing_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.metric(
                        "Total Missing Values",
                        result["total_missing"]
                    )

            elif (
                operation == "fill"
                and missing_column is None
            ):
                st.warning(
                    "Select a specific column for custom filling."
                )

            elif (
                operation == "fill"
                and not fill_value.strip()
            ):
                st.warning("Please enter a fill value.")

            elif (
                operation in ["mean", "median"]
                and missing_column is not None
                and not pd.api.types.is_numeric_dtype(
                    current_df[missing_column]
                )
            ):
                st.warning(
                    "Mean and median can only be used "
                    "with numerical columns."
                )

            else:

                result = handle_missing_values(
                    current_df,
                    operation=operation,
                    column=missing_column,
                    value=fill_value
                )

                if "error" in result:
                    st.error(result["error"])

                else:
                    new_df = result["cleaned_df"]

                    st.session_state.cleaned_df = new_df.copy()

                    st.success(
                        "Missing value operation completed!"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Rows Before", len(current_df))
                    col2.metric("Rows After", len(new_df))

                    col3.metric(
                        "Missing Values Remaining",
                        result["remaining_missing"]
                    )

                    show_dataset_preview(new_df)

    # ----------------------------------------------
    # CONVERT DATA TYPES
    # ----------------------------------------------

    with st.expander("Convert Data Types"):

        current_df = st.session_state.cleaned_df

        selected_column = st.selectbox(
            "Select column",
            current_df.columns.tolist(),
            key="datatype_column"
        )

        target_type = st.selectbox(
            "Select target data type",
            ["numeric", "integer", "string", "datetime", "category"],
            key="target_datatype"
        )

        if st.button("Convert Data Type"):

            current_df = st.session_state.cleaned_df.copy()

            result = convert_data_type(
                current_df,
                column=selected_column,
                target_type=target_type
            )

            if "error" in result:
                st.error(result["error"])

            else:
                new_df = result["cleaned_df"]

                st.session_state.cleaned_df = new_df.copy()

                st.success("Data type converted successfully!")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Original Type",
                    result["original_type"]
                )

                col2.metric(
                    "New Type",
                    result["new_type"]
                )

                col3.metric(
                    "New Missing Values",
                    result["new_missing_values"]
                )

                st.caption(
                    "Values that cannot be converted may become missing."
                )

                show_dataset_preview(new_df)

    # ----------------------------------------------
    # HANDLE OUTLIERS
    # ----------------------------------------------

    with st.expander("Handle Outliers"):

        current_df = st.session_state.cleaned_df

        numeric_columns = current_df.select_dtypes(
            include="number"
        ).columns.tolist()

        if not numeric_columns:

            st.info(
                "No numerical columns available for outlier handling."
            )

        else:

            selected_column = st.selectbox(
                "Select numerical column",
                numeric_columns,
                key="outlier_column"
            )

            outlier_method = st.selectbox(
                "Choose operation",
                ["remove", "cap"],
                key="outlier_method"
            )

            if st.button("Apply Outlier Handling"):

                current_df = st.session_state.cleaned_df.copy()

                result = handle_outliers(
                    current_df,
                    column=selected_column,
                    method=outlier_method
                )

                if "error" in result:
                    st.error(result["error"])

                else:
                    new_df = result["cleaned_df"]

                    st.session_state.cleaned_df = new_df.copy()

                    st.success("Outlier handling completed!")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Outliers Found",
                        result["outliers_found"]
                    )

                    col2.metric("Rows Before", len(current_df))
                    col3.metric("Rows After", len(new_df))

                    st.write(
                        "Lower Bound:",
                        result["lower_bound"]
                    )

                    st.write(
                        "Upper Bound:",
                        result["upper_bound"]
                    )

                    show_dataset_preview(new_df)

    # ----------------------------------------------
    # STANDARDIZE CATEGORIES
    # ----------------------------------------------

    with st.expander("Standardize Categories"):

        current_df = st.session_state.cleaned_df

        categorical_columns = current_df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if not categorical_columns:

            st.info("No categorical columns available.")

        else:

            selected_column = st.selectbox(
                "Select categorical column",
                categorical_columns,
                key="standardize_column"
            )

            unique_values = current_df[selected_column].dropna().unique()

            st.write(
                f"Total unique values: {len(unique_values)}"
            )

            st.caption(
                "You can replace one category at a time."
            )

            old_value = st.text_input(
                "Enter existing value",
                key="old_category"
            )

            new_value = st.text_input(
                "Enter replacement value",
                key="new_category"
            )

            if st.button("Standardize Category"):

                current_df = st.session_state.cleaned_df.copy()

                if not old_value.strip():
                    st.warning("Please enter an existing value.")

                else:

                    result = standardize_categories(
                        current_df,
                        column=selected_column,
                        replacements={old_value: new_value}
                    )

                    if "error" in result:
                        st.error(result["error"])

                    else:
                        new_df = result["cleaned_df"]

                        st.session_state.cleaned_df = new_df.copy()

                        st.success(
                            "Category standardized successfully!"
                        )

                        st.metric(
                            "Values Changed",
                            result["changed_values"]
                        )

                        st.write("Updated unique values:")

                        st.write(
                            new_df[selected_column]
                            .dropna()
                            .unique()
                            .tolist()[:20]
                        )

                        show_dataset_preview(new_df)

    # ----------------------------------------------
    # REMOVE COLUMNS
    # ----------------------------------------------

    with st.expander("Remove Columns"):

        current_df = st.session_state.cleaned_df

        selected_columns = st.multiselect(
            "Select columns to remove",
            current_df.columns.tolist(),
            key="columns_to_remove"
        )

        if st.button("Remove Selected Columns"):

            current_df = st.session_state.cleaned_df.copy()

            if not selected_columns:

                st.warning("Please select at least one column.")

            else:

                result = remove_columns(
                    current_df,
                    columns=selected_columns
                )

                if "error" in result:
                    st.error(result["error"])

                else:
                    new_df = result["cleaned_df"]

                    st.session_state.cleaned_df = new_df.copy()

                    st.success("Columns removed successfully!")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Columns Removed",
                        result["total_removed"]
                    )

                    col2.metric(
                        "Remaining Columns",
                        len(new_df.columns)
                    )

                    st.write(
                        "Removed Columns:",
                        result["removed_columns"]
                    )

                    show_dataset_preview(new_df)

    # ----------------------------------------------
    # STANDARDIZE TEXT
    # ----------------------------------------------

    with st.expander("Standardize Text"):

        current_df = st.session_state.cleaned_df

        text_columns = current_df.select_dtypes(
            include=["object", "string"]
        ).columns.tolist()

        if not text_columns:

            st.info("No text columns available.")

        else:

            selected_column = st.selectbox(
                "Select text column",
                text_columns,
                key="text_standardize_column"
            )

            text_operation = st.selectbox(
                "Choose text operation",
                ["strip", "lower", "upper", "title"],
                key="text_standardize_operation"
            )

            if st.button("Standardize Text"):

                current_df = st.session_state.cleaned_df.copy()

                result = standardize_text(
                    current_df,
                    column=selected_column,
                    operation=text_operation
                )

                if "error" in result:
                    st.error(result["error"])

                else:
                    new_df = result["cleaned_df"]

                    st.session_state.cleaned_df = new_df.copy()

                    st.success("Text standardized successfully!")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Values Changed",
                        result["changed_values"]
                    )

                    col2.metric("Total Rows", len(new_df))

                    show_dataset_preview(new_df)

    # --------------------------------------------------
    # 4. AI ANALYSIS
    # --------------------------------------------------

    st.divider()
    st.header("4. Analyze Your Data Using AI")

    question = st.text_input(
        "What would you like to know about this dataset?",
        placeholder="Example: Which region has the highest sales?"
    )

    if st.button("Analyze", disabled=not question.strip()):

        with st.spinner("Analyzing your dataset..."):

            # Always use the latest cleaned dataset
            current_df = st.session_state.cleaned_df.copy()

            answer = analyze_question(
                question,
                current_df
            )

        st.subheader("AI Analysis")

        if answer:
            st.markdown(answer)

        else:
            st.warning(
                "The AI could not generate a response."
            )

    # --------------------------------------------------
    # 5. DOWNLOAD CLEANED DATASET
    # --------------------------------------------------

    st.divider()
    st.header("5. Download Cleaned Dataset")

    st.write(
        "Download your dataset after applying cleaning operations."
    )

    cleaned_df = st.session_state.cleaned_df

    col1, col2 = st.columns(2)

    with col1:

        csv_data = cleaned_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

    with col2:

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            cleaned_df.to_excel(
                writer,
                index=False,
                sheet_name="Cleaned Data"
            )

        st.download_button(
            label="Download Excel",
            data=excel_buffer.getvalue(),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

else:

    st.info("Please upload a dataset to get started.")
