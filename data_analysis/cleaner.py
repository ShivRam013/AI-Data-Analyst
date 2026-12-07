import pandas as pd


def remove_duplicates(df, subset=None, keep="first"):
    """Remove duplicate rows from a copy of the dataset."""

    # Validate the keep option
    if keep not in ["first", "last", False]:
        return {"error": "keep must be 'first', 'last', or False."}

    # Convert a single column name into a list
    if isinstance(subset, str):
        subset = [subset]

    # Validate selected columns
    if subset is not None:
        if not isinstance(subset, list) or not subset:
            return {"error": "Provide valid columns or None."}

        missing = [col for col in subset if col not in df.columns]

        if missing:
            return {"error": f"Columns not found: {missing}"}

    # Work on a separate copy
    cleaned_df = df.drop_duplicates(
        subset=subset,
        keep=keep
    ).copy()

    return {
        "cleaned_df": cleaned_df,
        "original_rows": len(df),
        "remaining_rows": len(cleaned_df),
        "removed_duplicates": len(df) - len(cleaned_df),
        "compared_columns": (
            df.columns.tolist() if subset is None else subset
        ),
        "keep": keep
    }


def handle_missing_values(df, operation="detect", column=None, value=None):
    """Handle missing values on a separate copy of the dataset."""

    cleaned_df = df.copy()

    # Detect missing values
    if operation == "detect":
        return {
            "missing_values": cleaned_df.isnull().sum().to_dict(),
            "total_missing": int(cleaned_df.isnull().sum().sum())
        }

    # Validate selected column
    if column is not None and column not in cleaned_df.columns:
        return {"error": f"Column '{column}' not found."}

    # Remove rows containing missing values
    if operation == "drop":
        original_rows = len(cleaned_df)

        if column:
            cleaned_df = cleaned_df.dropna(subset=[column])
        else:
            cleaned_df = cleaned_df.dropna()

        return {
            "cleaned_df": cleaned_df,
            "removed_rows": original_rows - len(cleaned_df),
            "remaining_rows": len(cleaned_df)
        }

    # Fill missing values
    if operation == "fill":
        if column is None:
            return {"error": "Please provide a column name."}

        if value is None:
            return {"error": "Please provide a fill value."}

        cleaned_df[column] = cleaned_df[column].fillna(value)

    # Fill using mean, median, or mode
    elif operation in ["mean", "median", "mode"]:
        columns = [column] if column else cleaned_df.columns.tolist()

        for col in columns:
            if cleaned_df[col].isnull().sum() == 0:
                continue

            if operation in ["mean", "median"]:
                if not pd.api.types.is_numeric_dtype(cleaned_df[col]):
                    continue

                fill_value = (
                    cleaned_df[col].mean()
                    if operation == "mean"
                    else cleaned_df[col].median()
                )
            else:
                modes = cleaned_df[col].mode()

                if modes.empty:
                    continue

                fill_value = modes.iloc[0]

            cleaned_df[col] = cleaned_df[col].fillna(fill_value)

    else:
        return {"error": "Unsupported operation."}

    return {
        "cleaned_df": cleaned_df,
        "remaining_missing": int(cleaned_df.isnull().sum().sum()),
        "operation": operation
    }

def convert_data_type(df, column, target_type):
    """Convert a column's data type on a separate copy."""

    cleaned_df = df.copy()

    # Match column names without case sensitivity
    columns = {col.lower(): col for col in cleaned_df.columns}
    column = columns.get(column.lower())

    if column is None:
        return {"error": "Column not found in dataset."}

    try:
        if target_type == "numeric":
            cleaned_df[column] = pd.to_numeric(
                cleaned_df[column],
                errors="coerce"
            )

        elif target_type == "integer":
            cleaned_df[column] = pd.to_numeric(
                cleaned_df[column],
                errors="coerce"
            ).astype("Int64")

        elif target_type == "string":
            cleaned_df[column] = cleaned_df[column].astype("string")

        elif target_type == "datetime":
            cleaned_df[column] = pd.to_datetime(
                cleaned_df[column],
                errors="coerce"
            )

        elif target_type == "category":
            cleaned_df[column] = cleaned_df[column].astype("category")

        else:
            return {"error": "Unsupported target data type."}

        return {
            "cleaned_df": cleaned_df,
            "column": column,
            "original_type": str(df[column].dtype),
            "new_type": str(cleaned_df[column].dtype),
            "new_missing_values": int(cleaned_df[column].isnull().sum())
        }

    except (ValueError, TypeError) as exc:
        return {"error": f"Conversion failed: {exc}"}

    

def handle_outliers(df, column, method="remove"):
    """Remove or cap outliers using the IQR method."""

    cleaned_df = df.copy()

    # Validate method
    if method not in ["remove", "cap"]:
        return {"error": "Method must be 'remove' or 'cap'."}

    # Match column names without case sensitivity
    columns = {col.lower(): col for col in cleaned_df.columns}
    column = columns.get(column.lower())

    if column is None:
        return {"error": "Column not found in dataset."}

    # Check numerical column
    if not pd.api.types.is_numeric_dtype(cleaned_df[column]):
        return {"error": "Outlier handling requires a numeric column."}

    if cleaned_df[column].notna().sum() == 0:
        return {"error": "Column contains no valid numeric values."}

    # Calculate IQR boundaries
    q1 = cleaned_df[column].quantile(0.25)
    q3 = cleaned_df[column].quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    # Identify outliers
    outliers = (
        (cleaned_df[column] < lower_bound) |
        (cleaned_df[column] > upper_bound)
    )

    original_rows = len(cleaned_df)
    outlier_count = int(outliers.sum())

    # Remove outlier rows
    if method == "remove":
        cleaned_df = cleaned_df.loc[~outliers].copy()

    # Cap outlier values
    elif method == "cap":
        cleaned_df[column] = cleaned_df[column].clip(
            lower=lower_bound,
            upper=upper_bound
        )

    return {
        "cleaned_df": cleaned_df,
        "column": column,
        "method": method,
        "original_rows": original_rows,
        "remaining_rows": len(cleaned_df),
        "outliers_found": outlier_count,
        "affected_rows": outlier_count,
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound)
    }
def standardize_categories(df, column, replacements):
    """Replace inconsistent categorical values in a copied dataset."""

    cleaned_df = df.copy()

    # Match column names without case sensitivity
    columns = {col.lower(): col for col in cleaned_df.columns}
    column = columns.get(column.lower())

    if column is None:
        return {"error": "Column not found in dataset."}

    if not isinstance(replacements, dict) or not replacements:
        return {"error": "Provide a valid replacement dictionary."}

    if not (
        pd.api.types.is_string_dtype(cleaned_df[column])
        or cleaned_df[column].dtype == "object"
        or isinstance(cleaned_df[column].dtype, pd.CategoricalDtype)
    ):
        return {"error": "This operation requires a categorical or text column."}

    # Convert to string for case-insensitive matching
    replacement_map = {
        str(old).strip().casefold(): new
        for old, new in replacements.items()
    }

    def replace_value(value):
        if pd.isna(value):
            return value

        key = str(value).strip().casefold()
        return replacement_map.get(key, value)

    original_values = cleaned_df[column].copy()

    cleaned_df[column] = cleaned_df[column].map(replace_value)

    changed_values = int(
        (original_values != cleaned_df[column]).fillna(False).sum()
    )

    return {
        "cleaned_df": cleaned_df,
        "column": column,
        "changed_values": changed_values,
        "replacements": replacements
    }


def remove_columns(df, columns):
    """Remove selected columns from a copy of the dataset."""

    cleaned_df = df.copy()

    if not isinstance(columns, list) or not columns:
        return {"error": "Provide at least one column to remove."}

    # Match column names without case sensitivity
    column_map = {col.lower(): col for col in cleaned_df.columns}

    actual_columns = []

    for column in columns:
        if not isinstance(column, str):
            return {"error": "Column names must be strings."}

        actual_column = column_map.get(column.strip().lower())

        if actual_column is None:
            return {"error": f"Column '{column}' not found."}

        if actual_column not in actual_columns:
            actual_columns.append(actual_column)

    cleaned_df = cleaned_df.drop(columns=actual_columns)

    return {
        "cleaned_df": cleaned_df,
        "removed_columns": actual_columns,
        "remaining_columns": cleaned_df.columns.tolist(),
        "total_removed": len(actual_columns)
    }



def generate_cleaning_report(original_df, cleaned_df, operation):
    """Generate a report comparing the original and cleaned datasets."""

    original_rows = len(original_df)
    cleaned_rows = len(cleaned_df)

    original_columns = original_df.columns.tolist()
    cleaned_columns = cleaned_df.columns.tolist()

    original_missing = int(original_df.isnull().sum().sum())
    cleaned_missing = int(cleaned_df.isnull().sum().sum())

    original_duplicates = int(original_df.duplicated().sum())
    cleaned_duplicates = int(cleaned_df.duplicated().sum())

    return {
        "operation": operation,

        "rows_before": original_rows,
        "rows_after": cleaned_rows,
        "rows_removed": original_rows - cleaned_rows,

        "columns_before": len(original_columns),
        "columns_after": len(cleaned_columns),

        "columns_removed": [
            col for col in original_columns
            if col not in cleaned_columns
        ],

        "columns_added": [
            col for col in cleaned_columns
            if col not in original_columns
        ],

        "missing_before": original_missing,
        "missing_after": cleaned_missing,
        "missing_values_reduced": original_missing - cleaned_missing,

        "duplicates_before": original_duplicates,
        "duplicates_after": cleaned_duplicates,
        "duplicates_removed": original_duplicates - cleaned_duplicates
    }



def standardize_text(df, column, operation="strip"):
    """Standardize text formatting in a selected column."""

    if column not in df.columns:
        return {"error": f"Column '{column}' does not exist."}

    valid_operations = ["strip", "lower", "upper", "title"]

    if operation not in valid_operations:
        return {
            "error": f"Operation must be one of {valid_operations}."
        }

    if not (
        pd.api.types.is_object_dtype(df[column])
        or pd.api.types.is_string_dtype(df[column])
    ):
        return {"error": "Selected column must contain text data."}

    cleaned_df = df.copy()

    def standardize(value):
        if not isinstance(value, str):
            return value

        if operation == "strip":
            return value.strip()
        elif operation == "lower":
            return value.lower()
        elif operation == "upper":
            return value.upper()
        elif operation == "title":
            return value.title()

    original_values = cleaned_df[column].copy()

    cleaned_df[column] = cleaned_df[column].apply(standardize)

    changed_values = (
        original_values != cleaned_df[column]
    ).sum()

    return {
        "cleaned_df": cleaned_df,
        "column": column,
        "operation": operation,
        "changed_values": int(changed_values)
    }