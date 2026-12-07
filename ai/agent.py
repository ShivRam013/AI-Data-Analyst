
import json

from ai.llm import client

from ai.tools import (
    categorical_crosstab,
    get_dataset_info,
    get_summary,
    get_missing_values,
    get_column_values,
    get_column_statistics,
    filter_data,
    sort_data,
    group_data,
    get_duplicates,
    get_correlation,
    get_value_counts,
    get_categorical_summary,
    detect_outliers,
    get_top_bottom_records,
    create_pivot_table,
    sample_data,
    analyze_dates,
    inspect_data_types
)

from data_analysis.cleaner import (
    remove_duplicates,
    handle_missing_values,
    convert_data_type,
    handle_outliers,
    standardize_categories,
    remove_columns,
    generate_cleaning_report
)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_dataset_info",
            "description": "Get the number of rows, columns, and data types.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_summary",
            "description": "Get statistical summary of numeric columns.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_missing_values",
            "description": "Get missing values for every column.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_column_values",
            "description": "Get all unique values stored in a specific column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "The exact name of the column."
                    }
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_column_statistics",
            "description": "Calculate mean, median, minimum, maximum, and sum for a numeric column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {
                        "type": "string",
                        "description": "The exact name of the numeric column."
                    }
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "filter_data",
            "description": "Filter dataset rows using a column, comparison operator, and value.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "operator": {
                        "type": "string",
                        "enum": ["==", "!=", ">", "<", ">=", "<="]
                    },
                    "value": {"type": "string"}
                },
                "required": ["column", "operator", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "sort_data",
            "description": "Sort dataset rows by a selected column in ascending or descending order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "ascending": {"type": "boolean"}
                },
                "required": ["column", "ascending"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "group_data",
            "description": "Group dataset by a column and calculate sum, mean, count, max, or min for another column.",
            "parameters": {
                "type": "object",
                "properties": {
                    "group_column": {"type": "string"},
                    "target_column": {"type": "string"},
                    "operation": {
                        "type": "string",
                        "enum": ["sum", "mean", "count", "max", "min"]
                    }
                },
                "required": ["group_column", "target_column", "operation"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_duplicates",
            "description": "Find duplicate rows in the dataset and return up to 20 duplicate records.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_correlation",
            "description": "Calculate the Pearson correlation matrix between all numeric columns.",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_value_counts",
            "description": (
                "Use this tool when the user asks to count, frequency, "
                "number of occurrences, or distribution of each unique "
                "value in a specific column."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"}
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_categorical_summary",
            "description": (
                "Use this tool when the user asks for a categorical "
                "column summary, most frequent category, least frequent "
                "category, or overall category distribution."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"}
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "detect_outliers",
            "description": (
                "Use this tool when the user asks to detect, find, "
                "identify, or analyze outliers in a numerical column."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"}
                },
                "required": ["column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_bottom_records",
            "description": (
                "Use this tool when the user asks for top, bottom, "
                "highest, lowest, largest, smallest, best, or worst records."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "n": {"type": "integer"},
                    "order": {
                        "type": "string",
                        "enum": ["top", "bottom"]
                    }
                },
                "required": ["column", "order"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_pivot_table",
            "description": (
                "Create a pivot table to summarize numerical data "
                "across two categorical columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "index": {"type": "string"},
                    "columns": {"type": "string"},
                    "values": {"type": "string"},
                    "operation": {
                        "type": "string",
                        "enum": ["sum", "mean", "count", "min", "max"]
                    }
                },
                "required": ["index", "columns", "values", "operation"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "sample_data",
            "description": "Get random rows or a percentage sample of the dataset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "percentage": {"type": "number"}
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_dates",
            "description": (
                "Analyze data over time. Use for daily, monthly, or yearly "
                "trends, order counts, sales trends, and profit trends."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "date_column": {"type": "string"},
                    "target_column": {
                        "type": ["string", "null"]
                    },
                    "operation": {
                        "type": "string",
                        "enum": ["count", "sum", "mean", "min", "max"]
                    },
                    "frequency": {
                        "type": "string",
                        "enum": ["day", "month", "year"]
                    }
                },
                "required": ["date_column", "operation", "frequency"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_data_types",
            "description": (
                "Use this tool specifically when the user asks to inspect, "
                "check, list, or identify data types of dataset columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "categorical_crosstab",
            "description": (
                "Compare the frequency or distribution of two categorical "
                "columns. Use for Category versus Region counts or "
                "Ship Mode across Segments."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "row_column": {"type": "string"},
                    "column_column": {"type": "string"}
                },
                "required": ["row_column", "column_column"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_duplicates",
            "description": (
                "Remove duplicate rows. Use subset for specified columns "
                "or null to compare all columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subset": {
                        "type": ["array", "null"],
                        "items": {"type": "string"}
                    },
                    "keep": {
                        "type": "string",
                        "enum": ["first", "last", "False"]
                    }
                },
                "required": ["subset", "keep"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "handle_missing_values",
            "description": (
                "Inspect or handle missing, null, or NaN values. "
                "Operations: detect, drop, fill, mean, median, mode."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["detect", "drop", "fill", "mean", "median", "mode"]
                    },
                    "column": {"type": ["string", "null"]},
                    "value": {"type": ["string", "number", "null"]}
                },
                "required": ["operation", "column", "value"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "convert_data_type",
            "description": (
                "Convert a dataset column to numeric, integer, string, "
                "datetime, or category."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "target_type": {
                        "type": "string",
                        "enum": ["numeric", "integer", "string", "datetime", "category"]
                    }
                },
                "required": ["column", "target_type"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "handle_outliers",
            "description": (
                "Remove or cap extreme values in a numerical column "
                "using the IQR method."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "method": {
                        "type": "string",
                        "enum": ["remove", "cap"]
                    }
                },
                "required": ["column", "method"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "standardize_categories",
            "description": (
                "Replace inconsistent categorical values with consistent "
                "values using a mapping explicitly provided by the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "replacements": {
                        "type": "object",
                        "additionalProperties": {"type": "string"}
                    }
                },
                "required": ["column", "replacements"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_columns",
            "description": (
                "Remove one or more unwanted columns explicitly requested "
                "by the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"}
                    }
                },
                "required": ["columns"]
            }
        }
    }
]


def generate_final_response(question, tool_results):

    prompt = f"""
    You are an expert AI Data Analyst.

    The user asked:
    {question}

    The following are the results returned by the dataset analysis tools:

    {json.dumps(tool_results, indent=2, default=str)}

    Instructions:
    1. Answer the user's question using the tool results.
    2. Explain the results in simple, professional language.
    3. Include important numbers and findings.
    4. Use headings and bullet points where appropriate.
    5. Do not invent values or make unsupported conclusions.
    6. If a tool returned an error, explain it clearly.
    7. For cleaning operations, explain what changed.
    8. Do not expose internal tool names or raw JSON.
    9. Keep the answer concise but informative.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "You are a professional data analyst."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        timeout=30
    )

    return response.choices[0].message.content





def analyze_question(question, df):

    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI Data Analyst. "
                "Use the available tools to analyze the dataset."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        timeout=30
    )

    message = response.choices[0].message
    if message.tool_calls:

        for tool_call in message.tool_calls:

            print("\nSelected Tool:", tool_call.function.name)

            print(
                "Arguments:",
                tool_call.function.arguments
            )

    else:
        print("\nNo tool selected by the AI.")

    if not message.tool_calls:
        return message.content

    tool_results = []

    for tool_call in message.tool_calls[:5]:

        tool_name = tool_call.function.name

        arguments = json.loads(
            tool_call.function.arguments
        )

        if tool_name == "get_dataset_info":
            result = get_dataset_info(df)

        elif tool_name == "get_summary":
            result = get_summary(df)

        elif tool_name == "get_missing_values":
            result = get_missing_values(df)

        elif tool_name == "get_column_values":
            result = get_column_values(df, arguments["column"])

        elif tool_name == "get_column_statistics":
            result = get_column_statistics(df, arguments["column"])

        elif tool_name == "filter_data":
            result = filter_data(
                df,
                arguments["column"],
                arguments["operator"],
                arguments["value"]
            )

        elif tool_name == "sort_data":
            result = sort_data(
                df,
                arguments["column"],
                arguments["ascending"]
            )

        elif tool_name == "group_data":
            result = group_data(
                df,
                arguments["group_column"],
                arguments["target_column"],
                arguments["operation"]
            )

        elif tool_name == "get_duplicates":
            result = get_duplicates(df)

        elif tool_name == "get_correlation":
            result = get_correlation(df)

        elif tool_name == "get_value_counts":
            result = get_value_counts(df, arguments["column"])

        elif tool_name == "get_categorical_summary":
            result = get_categorical_summary(df, arguments["column"])

        elif tool_name == "detect_outliers":
            result = detect_outliers(df, arguments["column"])

        elif tool_name == "get_top_bottom_records":
            result = get_top_bottom_records(
                df,
                arguments["column"],
                arguments.get("n", 10),
                arguments["order"]
            )

        elif tool_name == "create_pivot_table":
            result = create_pivot_table(
                df,
                arguments["index"],
                arguments["columns"],
                arguments["values"],
                arguments.get("operation", "sum")
            )

        elif tool_name == "sample_data":
            result = sample_data(
                df,
                n=arguments.get("n", 10),
                percentage=arguments.get("percentage")
            )

        elif tool_name == "analyze_dates":
            result = analyze_dates(
                df,
                date_column=arguments["date_column"],
                target_column=arguments.get("target_column"),
                operation=arguments.get("operation", "count"),
                frequency=arguments.get("frequency", "month")
            )

        elif tool_name == "inspect_data_types":
            result = inspect_data_types(df)

        elif tool_name == "categorical_crosstab":
            result = categorical_crosstab(
                df,
                arguments["row_column"],
                arguments["column_column"]
            )

        elif tool_name == "remove_duplicates":
            keep = arguments.get("keep", "first")

            if keep == "False":
                keep = False

            result = remove_duplicates(
                df,
                subset=arguments.get("subset"),
                keep=keep
            )

        elif tool_name == "handle_missing_values":
            result = handle_missing_values(
                df,
                operation=arguments.get("operation", "detect"),
                column=arguments.get("column"),
                value=arguments.get("value")
            )

        elif tool_name == "convert_data_type":
            result = convert_data_type(
                df,
                column=arguments["column"],
                target_type=arguments["target_type"]
            )

        elif tool_name == "handle_outliers":
            result = handle_outliers(
                df,
                column=arguments["column"],
                method=arguments.get("method", "remove")
            )

        elif tool_name == "standardize_categories":
            result = standardize_categories(
                df,
                column=arguments["column"],
                replacements=arguments["replacements"]
            )

        elif tool_name == "remove_columns":
            result = remove_columns(
                df,
                columns=arguments["columns"]
            )

        else:
            result = {"error": "Unknown tool"}

        # Generate a report only when cleaning produced a preview
        if (
            isinstance(result, dict)
            and "cleaned_df" in result
        ):
            result["cleaning_report"] = generate_cleaning_report(
                df,
                result["cleaned_df"],
                tool_name
            )

            # Convert the DataFrame to records for JSON serialization
            cleaned_df = result.pop("cleaned_df")
            result["cleaned_data"] = cleaned_df.to_dict(orient="records")
            result["cleaned_columns"] = cleaned_df.columns.tolist()

        tool_results.append({
            "tool": tool_name,
            "result": result
        })

    return generate_final_response(
        question,
        tool_results
    )
