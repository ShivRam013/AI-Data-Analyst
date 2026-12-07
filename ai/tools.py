import pandas as pd


def get_dataset_info(df):
    """description: ONLY use this tool when the user asks for the number of rows, number of columns, or data types.,
    Return basic information about the dataset."""

    return {
        "rows": len(df),
        "columns": list(df.columns),
        "data_types": df.dtypes.astype(str).to_dict(),
    }


def get_summary(df):
    """Return statistical summary of numeric columns."""

    return df.describe().to_dict()


def get_missing_values(df):
    """Return missing values for each column."""

    return df.isnull().sum().to_dict()

def get_column_values(df, column):
    """description: Use this tool when the user asks for the actual values, unique values, categories, products, names, or entries contained in a specific column.,
    Return unique values from a column."""

    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}

    return df[column].dropna().unique().tolist()

def get_column_statistics(df, column):
    """Calculate basic statistics for a numeric column."""

    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}

    if not pd.api.types.is_numeric_dtype(df[column]):
        return {"error": f"Column '{column}' is not numeric."}

    return {
        "column": column,
        "mean": float(df[column].mean()),
        "median": float(df[column].median()),
        "minimum": float(df[column].min()),
        "maximum": float(df[column].max()),
        "sum": float(df[column].sum()),
    }
def filter_data(df, column, operator, value):
    """Filter rows based on a column condition."""

    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}

    try:
        # Convert value to the same type as the column
        if pd.api.types.is_numeric_dtype(df[column]):
            value = float(value)

            # Convert to integer if the column is integer
            if pd.api.types.is_integer_dtype(df[column]):
                value = int(value)

        elif pd.api.types.is_bool_dtype(df[column]):
            value = str(value).lower() == "true"

        else:
            value = str(value)

        if operator == "==":
            filtered_df = df[df[column] == value]

        elif operator == "!=":
            filtered_df = df[df[column] != value]

        elif operator == ">":
            filtered_df = df[df[column] > value]

        elif operator == "<":
            filtered_df = df[df[column] < value]

        elif operator == ">=":
            filtered_df = df[df[column] >= value]

        elif operator == "<=":
            filtered_df = df[df[column] <= value]

        else:
            return {"error": f"Unsupported operator: {operator}"}

        return {
            "total_matching_rows": len(filtered_df),
            "displayed_rows": min(len(filtered_df), 20),
            "data": filtered_df.head(20).to_dict(orient="records"),
            "message": "Showing maximum 20 matching records."
        }

    except Exception as e:
        return {"error": str(e)}

def sort_data(df, column, ascending=True):
    """Sort dataset based on a selected column."""

    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}

    try:
        sorted_df = df.sort_values(
            by=column,
            ascending=ascending
        )

        return {
            "data": sorted_df.head(20).to_dict(orient="records"),
            "total_rows": len(sorted_df),
            "sorted_by": column,
            "order": "Ascending" if ascending else "Descending"
        }

    except Exception as e:
        return {"error": str(e)}

def group_data(df, group_column, target_column, operation):
    """Group data and perform an aggregation."""

    if group_column not in df.columns:
        return {"error": f"Column '{group_column}' not found."}

    if target_column not in df.columns:
        return {"error": f"Column '{target_column}' not found."}

    try:
        grouped = df.groupby(group_column)[target_column]

        if operation == "sum":
            result = grouped.sum()

        elif operation == "mean":
            result = grouped.mean()

        elif operation == "count":
            result = grouped.count()

        elif operation == "max":
            result = grouped.max()

        elif operation == "min":
            result = grouped.min()

        else:
            return {"error": "Unsupported aggregation operation."}

        return {
            "group_column": group_column,
            "target_column": target_column,
            "operation": operation,
            "data": result.reset_index().to_dict(orient="records")
        }

    except Exception as e:
        return {"error": str(e)}

def get_duplicates(df):
    """Identify duplicate rows in the dataset."""

    duplicate_df = df[df.duplicated(keep=False)]

    return {
        "total_duplicate_rows": len(duplicate_df),
        "data": duplicate_df.head(20).to_dict(orient="records")
    }

def get_correlation(df):
    """Calculate correlations between numeric columns."""

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        return {
            "error": "At least two numeric columns are required."
        }

    correlation = numeric_df.corr()

    return {
        "columns": list(correlation.columns),
        "matrix": correlation.round(2).to_dict()
    }

def get_value_counts(df, column):
    """Count occurrences of each unique value in a column."""

    if column not in df.columns:
        return {"error": f"Column '{column}' not found."}

    try:
        counts = df[column].value_counts(dropna=False).head(20)

        data = [
            {
                "value": str(value),
                "count": int(count)
            }
            for value, count in counts.items()
        ]

        return {
            "column": column,
            "total_unique_values": int(df[column].nunique(dropna=True)),
            "data": data,
            "message": "Showing maximum 20 values."
        }

    except Exception as e:
        return {"error": str(e)}
    
def get_categorical_summary(df, column):
    """Generate a summary of a categorical column."""

    matching_column = next(
        (col for col in df.columns if col.lower() == column.lower()),
        None
    )

    if matching_column is None:
        return {"error": f"Column '{column}' not found."}

    try:
        series = df[matching_column].dropna()
        counts = series.value_counts()

        if counts.empty:
            return {"error": "This column has no non-missing values."}

        return {
            "column": matching_column,
            "total_values": int(len(series)),
            "unique_values": int(series.nunique()),
            "most_frequent_value": str(counts.index[0]),
            "most_frequent_count": int(counts.iloc[0]),
            "least_frequent_value": str(counts.index[-1]),
            "least_frequent_count": int(counts.iloc[-1]),
            "frequency_distribution": [
                {
                    "value": str(value),
                    "count": int(count)
                }
                for value, count in counts.head(20).items()
            ]
        }

    except Exception as e:
        return {"error": str(e)}

def detect_outliers(df, column):
    """Detect outliers using the IQR method."""

    matching_column = next(
        (col for col in df.columns if col.lower() == column.lower()),
        None
    )

    if matching_column is None:
        return {"error": f"Column '{column}' not found."}

    if not pd.api.types.is_numeric_dtype(df[matching_column]):
        return {"error": f"Column '{matching_column}' is not numeric."}

    try:
        series = df[matching_column].dropna()

        if series.empty:
            return {"error": "No valid numerical values found."}

        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        outliers = df[
            (df[matching_column] < lower_bound) |
            (df[matching_column] > upper_bound)
        ]

        return {
            "column": matching_column,
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "total_outliers": int(len(outliers)),
            "outlier_percentage": round(
                len(outliers) / len(series) * 100, 2
            ),
            "outlier_records": outliers.head(20).to_dict(orient="records"),
            "message": "Showing maximum 20 outlier records."
        }

    except Exception as e:
        return {"error": str(e)}
def get_top_bottom_records(df, column, n=10, order="top"):
    """Get top or bottom N records based on a column."""

    matching_column = next(
        (col for col in df.columns if col.lower() == column.lower()),
        None
    )

    if matching_column is None:
        return {"error": f"Column '{column}' not found."}

    try:
        if n < 1:
            return {"error": "Number of records must be at least 1."}

        if n > 100:
            return {"error": "Maximum 100 records can be displayed."}

        if order.lower() not in ["top", "bottom"]:
            return {"error": "Order must be 'top' or 'bottom'."}

        sorted_df = df.sort_values(
            by=matching_column,
            ascending=(order.lower() == "bottom")
        )

        records = sorted_df.head(n)

        return {
            "column": matching_column,
            "order": order,
            "requested_records": n,
            "data": records.to_dict(orient="records")
        }

    except Exception as e:
        return {"error": str(e)}
def create_pivot_table(df, index, columns, values, operation="sum"):
    """Create a pivot table from the dataset."""

    # Match column names without case sensitivity
    def find_column(name):
        return next(
            (col for col in df.columns if col.lower() == name.lower()),
            None
        )

    index_col = find_column(index)
    columns_col = find_column(columns)
    values_col = find_column(values)

    if not index_col or not columns_col or not values_col:
        return {"error": "One or more specified columns were not found."}

    if not pd.api.types.is_numeric_dtype(df[values_col]) and operation.lower() != "count":
        return {"error": f"'{values_col}' must be numeric for {operation}."}

    if operation.lower() not in ["sum", "mean", "count", "min", "max"]:
        return {"error": "Unsupported operation."}

    try:
        pivot = pd.pivot_table(
            df,
            index=index_col,
            columns=columns_col,
            values=values_col,
            aggfunc=operation.lower(),
            fill_value=0
        )

        return {
            "index": index_col,
            "columns": columns_col,
            "values": values_col,
            "operation": operation,
            "data": pivot.reset_index().to_dict(orient="records"),
            "message": "Pivot table created successfully."
        }

    except Exception as e:
        return {"error": str(e)}

def sample_data(df, n=10, percentage=None):
    """Retrieve a random sample of dataset records."""

    try:
        if df.empty:
            return {"error": "Dataset is empty."}

        if percentage is not None:
            if percentage <= 0 or percentage > 100:
                return {"error": "Percentage must be between 0 and 100."}

            sample_df = df.sample(frac=percentage / 100, random_state=42)

        else:
            if n < 1:
                return {"error": "Sample size must be at least 1."}

            if n > len(df):
                return {
                    "error": f"Requested {n} rows, but dataset has only {len(df)} rows."
                }

            sample_df = df.sample(n=n, random_state=42)

        return {
            "total_sampled_rows": len(sample_df),
            "data": sample_df.to_dict(orient="records"),
            "message": "Random sample generated successfully."
        }

    except Exception as e:
        return {"error": str(e)}
def analyze_dates(df, date_column, target_column=None, operation="count", frequency="month"):
    """Analyze dataset trends over time."""

    matching_column = next(
        (col for col in df.columns if col.lower() == date_column.lower()),
        None
    )

    if matching_column is None:
        return {"error": f"Date column '{date_column}' not found."}

    if frequency.lower() not in ["day", "month", "year"]:
        return {"error": "Frequency must be day, month, or year."}

    try:
        temp_df = df.copy()

        temp_df[matching_column] = pd.to_datetime(
            temp_df[matching_column],
            errors="coerce"
        )

        temp_df = temp_df.dropna(subset=[matching_column])

        if temp_df.empty:
            return {"error": "No valid dates found in this column."}

        if frequency.lower() == "day":
            temp_df["Time Period"] = temp_df[matching_column].dt.strftime("%Y-%m-%d")
        elif frequency.lower() == "month":
            temp_df["Time Period"] = temp_df[matching_column].dt.to_period("M").astype(str)
        else:
            temp_df["Time Period"] = temp_df[matching_column].dt.year

        if operation.lower() == "count":
            result = temp_df.groupby("Time Period").size().reset_index(name="count")

        else:
            if target_column is None:
                return {"error": "Please provide a target column for this operation."}

            target_col = next(
                (col for col in df.columns if col.lower() == target_column.lower()),
                None
            )

            if target_col is None:
                return {"error": f"Column '{target_column}' not found."}

            if not pd.api.types.is_numeric_dtype(df[target_col]):
                return {"error": f"Column '{target_col}' must be numeric."}

            if operation.lower() not in ["sum", "mean", "min", "max"]:
                return {"error": "Unsupported operation."}

            result = (
                temp_df.groupby("Time Period")[target_col]
                .agg(operation.lower())
                .reset_index()
            )

        return {
            "date_column": matching_column,
            "frequency": frequency,
            "operation": operation,
            "data": result.to_dict(orient="records"),
            "total_periods": len(result)
        }

    except Exception as e:
        return {"error": str(e)}
def inspect_data_types(df):
    """Inspect and categorize dataset column data types."""

    column_details = []

    for column in df.columns:
        dtype = str(df[column].dtype)

        if pd.api.types.is_numeric_dtype(df[column]):
            category = "Numerical"

        elif pd.api.types.is_datetime64_any_dtype(df[column]):
            category = "Date/Time"

        elif pd.api.types.is_bool_dtype(df[column]):
            category = "Boolean"

        else:
            category = "Categorical/Text"

        column_details.append({
            "column": column,
            "data_type": dtype,
            "category": category,
            "missing_values": int(df[column].isnull().sum()),
            "unique_values": int(df[column].nunique())
        })

    return {
        "total_columns": len(df.columns),
        "numerical_columns": sum(
            1 for item in column_details
            if item["category"] == "Numerical"
        ),
        "categorical_columns": sum(
            1 for item in column_details
            if item["category"] == "Categorical/Text"
        ),
        "columns": column_details
    }

def categorical_crosstab(df, row_column, column_column):
    """Create a frequency cross-tabulation between two categorical columns."""

    # Match column names without case sensitivity
    columns = {col.lower(): col for col in df.columns}

    row_column = columns.get(row_column.lower())
    column_column = columns.get(column_column.lower())

    if row_column is None:
        return {"error": "Row column not found in dataset."}

    if column_column is None:
        return {"error": "Column column not found in dataset."}

    if row_column == column_column:
        return {"error": "Please select two different columns."}

    # Generate cross-tabulation
    result = pd.crosstab(
        df[row_column],
        df[column_column]
    )

    return {
        "row_column": row_column,
        "column_column": column_column,
        "data": result.reset_index().to_dict(orient="records")
    }
