from databricks import sql
import pandas as pd
import os
from openai import OpenAI
from dotenv import load_dotenv
import time


load_dotenv()

DATABRICKS_HOSTNAME = input("Enter the Databricks Hostname: ")
SQL_WAREHOUSE_ID = input("Enter the SQL Warehouse ID: ")
DATABRICKS_ACCESS_TOKEN = input("Enter the Databricks Token: ")

client = OpenAI(
    api_key=DATABRICKS_ACCESS_TOKEN,
    base_url=f"https://{DATABRICKS_HOSTNAME}/serving-endpoints"
)

MODEL_ENDPOINT = os.getenv("MODEL_NAME")


def get_connection():
    return sql.connect(
        server_hostname=DATABRICKS_HOSTNAME,
        http_path=SQL_WAREHOUSE_ID,
        access_token=DATABRICKS_ACCESS_TOKEN
    )

# Generate ai based description for columns
def generate_ai_description(column, dtype, table):
    prompt = f"""
    You are a senior data engineer creating metadata for a data catalog.

    Generate a short, clear, developer-friendly column description.

    Guidelines:
    - Focus on business meaning and usage
    - Make it reusable across systems
    - Avoid repeating the exact column name
    - No explanations, no bullets, no quotes
    - Max 12 words

    Column: {column}
    Data Type: {dtype}
    Table: {table}

    Output: Only the description
    """

    response = client.chat.completions.create(
        model=MODEL_ENDPOINT,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content.strip()


# Rule based description
def rule_based_description(col):
    col = col.lower()

    if col.endswith("_id"):
        return f"Unique identifier for each {col.replace('_id','')} record"
    elif col.endswith("_date"):
        return f"Date when {col.replace('_date','')} occurred"
    elif col.endswith("_amount"):
        return f"Monetary value for {col.replace('_amount','')}"
    elif col.startswith("is_"):
        return f"Indicates whether {col.replace('is_','')}"
    
    return None

# Fetch the row count
def get_row_count(conn, full_table):
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT COUNT(*) FROM {full_table}")
        return cursor.fetchone()[0]
    finally:
        cursor.close()

# Fetch the sample data
def get_sample_data(conn, full_table, limit=3):
    cursor = conn.cursor()
    try:
        cursor.execute(f"SELECT * FROM {full_table} LIMIT {limit}")
        columns = [c[0] for c in cursor.description]
        rows = cursor.fetchall()

        # Convert to list of dicts
        return [dict(zip(columns, row)) for row in rows]

    finally:
        cursor.close()

# Fetch the column stats
def get_column_stats(conn, full_table, column):
    cursor = conn.cursor()
    try:
        query = f"""
        SELECT 
            COUNT(*) as total_count,
            COUNT({column}) as non_null_count,
            COUNT(DISTINCT {column}) as distinct_count
        FROM {full_table}
        """

        cursor.execute(query)
        total, non_null, distinct_count = cursor.fetchone()

        null_count = total - non_null
        null_rate = (null_count / total) if total > 0 else 0

        return {
            "null_count": null_count,
            "null_rate": round(null_rate, 4),
            "distinct_count": distinct_count
        }

    finally:
        cursor.close()

# AI based role
def generate_ai_role(column, dtype, table, stats):
    prompt = f"""
    You are a data modeling expert.

    Classify the column into EXACTLY ONE of these values:

    primary_key
    foreign_key
    measure
    dimension
    low_cardinality_dimension
    high_cardinality_dimension

    STRICT RULES:
    - Return ONLY one word from the list above
    - DO NOT explain
    - DO NOT add sentences
    - DO NOT add punctuation
    - DO NOT add new lines
    - Output must match exactly one of the values

    Column: {column}
    Data Type: {dtype}
    Table: {table}
    Null Rate: {stats["null_rate"]}
    Distinct Count: {stats["distinct_count"]}
    """

    response = client.chat.completions.create(
        model=MODEL_ENDPOINT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return response.choices[0].message.content.strip()


# Rule based column role
def classify_column_role_rule(col_name, distinct_count, row_count, dtype):
    ratio = distinct_count / row_count if row_count else 0
    col = col_name.lower()

    if col.endswith("_id") and ratio > 0.95:
        return "primary_key"
    elif col.endswith("_id") and ratio > 0.2:
        return "foreign_key"
    elif any(x in dtype.lower() for x in ["int", "decimal", "double", "float"]):
        return "measure"
    elif ratio < 0.05:
        return "low_cardinality_dimension"
    elif ratio > 0.95:
        return "high_cardinality_dimension"

    return None

# Fetch the meta data
def fetch_metadata_grouped(catalog: str, schema: str):
    query = f"""
    SELECT table_name, column_name, data_type, comment
    FROM `{catalog}`.information_schema.columns
    WHERE table_schema = '{schema}'
    """

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(query)
        rows = cursor.fetchall()

        metadata = {}

        for row in rows:
            table, col, dtype, desc = row
            full_table = f"{catalog}.{schema}.{table}"

            if full_table not in metadata:
                metadata[full_table] = {
                    "row_count": get_row_count(conn, full_table),
                    "sample_data": get_sample_data(conn, full_table),
                    "columns": []
                }

            if desc:
                final_desc = desc
            else:
                rb_desc = rule_based_description(col)

                if rb_desc:
                    final_desc = rb_desc
                else:
                    final_desc = generate_ai_description(col, dtype, table)
                    time.sleep(0.3)
            
            stats = get_column_stats(conn, full_table, col)

            # Step 1: Rule-based
            role = classify_column_role_rule(
                col,
                stats["distinct_count"],
                metadata[full_table]["row_count"],
                dtype
            )

            if role is None:
                role = generate_ai_role(col, dtype, table, stats)
                source = "llm"
            else:
                source = "rule"

            metadata[full_table]["columns"].append({
                "column": col,
                "type": dtype,
                "description": final_desc,
                "role": role,
                "role_source": source,
                "stats": stats
            })

    finally:
        cursor.close()
        conn.close()

    return metadata