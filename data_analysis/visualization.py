
import streamlit as st
import matplotlib.pyplot as plt


def show_numeric_distribution(df):
    """Display a histogram for a numerical column."""

    columns = df.select_dtypes(include="number").columns.tolist()

    if not columns:
        st.info("No numerical columns found.")
        return

    column = st.selectbox(
        "Select numerical column",
        columns,
        key="numeric_distribution"
    )

    fig, ax = plt.subplots()
    ax.hist(df[column].dropna(), bins=30, edgecolor="black")

    ax.set_title(f"Distribution of {column}")
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    st.pyplot(fig)
    plt.close(fig)


def show_categorical_distribution(df):
    """Display the most frequent values in a categorical column."""

    columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not columns:
        st.info("No categorical columns found.")
        return

    column = st.selectbox(
        "Select categorical column",
        columns,
        key="categorical_distribution"
    )

    st.bar_chart(df[column].value_counts().head(15))


def show_correlation_heatmap(df):
    """Display correlations between numerical columns."""

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.shape[1] < 2:
        st.info("At least two numerical columns are required.")
        return

    correlation = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(10, 6))

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        aspect="auto",
        vmin=-1,
        vmax=1
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))

    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation.columns)

    ax.set_title("Correlation Heatmap")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


def show_outlier_visualization(df):
    """Display a boxplot for a numerical column."""

    columns = df.select_dtypes(include="number").columns.tolist()

    if not columns:
        st.info("No numerical columns found.")
        return

    column = st.selectbox(
        "Select column for outlier visualization",
        columns,
        key="outlier_visualization"
    )

    fig, ax = plt.subplots()
    ax.boxplot(df[column].dropna())

    ax.set_title(f"Outlier Visualization: {column}")
    ax.set_ylabel(column)

    st.pyplot(fig)
    plt.close(fig)
