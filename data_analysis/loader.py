import pandas as pd


def load_dataset(uploaded_file):
    """Load CSV or Excel file into a DataFrame."""

    if uploaded_file.name.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    if uploaded_file.name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)

    raise ValueError("Unsupported file format.")