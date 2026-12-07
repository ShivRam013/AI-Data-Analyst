def create_analysis_prompt(question, profile):
    """Create a prompt containing dataset information."""

    return f"""
You are an AI Data Analyst.

Dataset information:
- Rows: {profile["rows"]}
- Columns: {profile["columns"]}
- Data types: {profile["data_types"]}
- Missing values: {profile["missing_values"]}

User question:
{question}

Explain how you would analyze this question using the dataset.
"""