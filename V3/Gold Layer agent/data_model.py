import json
import os
from openai import OpenAI
from dotenv import load_dotenv
from metadata import DATABRICKS_HOSTNAME, DATABRICKS_ACCESS_TOKEN, SQL_WAREHOUSE_ID
from databricks import sql

load_dotenv()

# configurations
MODEL_NAME = os.getenv("MODEL_NAME")
DATABRICKS_HOSTNAME = DATABRICKS_HOSTNAME
DATABRICKS_ACCESS_TOKEN = DATABRICKS_ACCESS_TOKEN

# Databricks client
client = OpenAI(
    api_key=DATABRICKS_ACCESS_TOKEN,
    base_url=f"https://{DATABRICKS_HOSTNAME}/serving-endpoints"
)

# ------------------------------
# Convert metadata → schema
# ------------------------------
def metadata_to_schema(metadata):
    schema = {}

    for table, details in metadata.items():

        schema[table] = []

        for col in details["columns"]:
            schema[table].append({
                "column": col["column"],
                "type": col["type"],
                "role": col.get("role", "unknown")
            })

    return schema


# Schema understanding (LLM)
def build_schema_prompt(schema):
    return f"""
    You are a data expert.

    Classify columns into:
    - measures (numbers like sales, amount)
    - dimensions (names, category, region)
    - primary key

    Return ONLY JSON. Do not use markdown.

    Schema:
    Columns: {schema['columns']}
    Data Types: {schema['dtypes']}
    Sample: {schema['sample_data']}
    """

# LLM Call
def call_llm(prompt):
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a senior data engineer."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content

# Clean LLM output
def clean_llm_output(result: str):
    result = result.strip()

    if result.startswith("```"):
        result = result.replace("```json", "")
        result = result.replace("```", "")

    return result.strip()

# Schema agent
def data_understanding_agent(data):
    print("\n Step 2: Understanding schema...")

    schema = analyze_schema(data)
    prompt = build_schema_prompt(schema)
    result = call_llm(prompt)

    try:
        cleaned = clean_llm_output(result)
        output = json.loads(cleaned)

        print("Schema understood")
        return output

    except Exception as e:
        print("Error:", e)
        print(result)
        return None

# Data model agent 
def build_model_prompt(schema_output):
    return f"""
    You are a senior data engineer.

    Using this schema classification:
    {schema_output}

    Create:
    - 1 Fact table
    - Dimension tables
    - Include grain (what one row represents)

    STRICT RULES:
    1. Fact → primary key + foreign keys + measures
    2. Dimensions → descriptive columns only
    3. Do NOT include measures in dimensions
    4. Date dimension → include date, year, month

    Return ONLY JSON. No explanation.
    """

def data_modeling_agent(schema_output):
    print("\n Step 3: Generating data model...")

    prompt = build_model_prompt(schema_output)
    result = call_llm(prompt)

    try:
        cleaned = clean_llm_output(result)
        output = json.loads(cleaned)

        print("Data model ready")
        return output

    except Exception as e:
        print("Error:", e)
        print(result)
        return None

# User approval
def get_user_approval(model):
    print("\nProposed Data Model:\n")
    print(json.dumps(model, indent=2))

    choice = input("\nDo you approve this model? (yes/no): ")
    return choice.lower()

def normalize_model(model):
    new_model = {
        "fact_table": {},
        "dimensions": []
    }

    def normalize_columns(cols):
        normalized = []
        for col in cols:
            if isinstance(col, dict):
                normalized.append(col)
            else:
                normalized.append({
                    "column": col,
                    "type": "STRING"
                })
        return normalized

    for key, value in model.items():

        if key.startswith("fact"):
            new_model["fact_table"] = {
                "name": key,
                "columns": normalize_columns(value.get("columns", []))
            }

        elif key.startswith("dim"):
            new_model["dimensions"].append({
                "name": key,
                "columns": normalize_columns(value.get("columns", []))
            })

    return new_model

def execute_sql(sql_query):
    with sql.connect(
        server_hostname=DATABRICKS_HOSTNAME,
        http_path=SQL_WAREHOUSE_ID,
        access_token=DATABRICKS_ACCESS_TOKEN
    ) as connection:

        with connection.cursor() as cursor:
            cursor.execute(sql_query)

def map_databricks_type(dtype):
    dtype = dtype.upper()

    if dtype in ["STRING", "TEXT"]:
        return "STRING"
    elif dtype in ["INT", "INTEGER"]:
        return "INT"
    elif dtype in ["LONG", "BIGINT"]:
        return "BIGINT"
    elif dtype in ["DOUBLE", "FLOAT", "DECIMAL"]:
        return "DOUBLE"
    elif dtype in ["DATE"]:
        return "DATE"
    else:
        return "STRING"

def deploy_to_databricks(model, catalog, schema):

    print("\n Deploying to Databricks...")

    # Step 1: Create schema if not exists
    create_schema_sql = f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}"
    execute_sql(create_schema_sql)

    # Step 2: Create fact table
    fact = model["fact_table"]

    fact_table_name = f"{catalog}.{schema}.{fact['name']}"

    fact_columns_sql = []
    for col in fact["columns"]:

        if isinstance(col, dict):
            col_name = col["column"]
            col_type = map_databricks_type(col.get("type", "STRING"))
        else:
            col_name = col
            col_type = "STRING"

        fact_columns_sql.append(f"{col_name} {col_type}")
 
    fact_sql = f"""
    CREATE TABLE IF NOT EXISTS {fact_table_name} (
        {', '.join(fact_columns_sql)}
    )
    """

    execute_sql(fact_sql)

    # Step 3: Create dimension tables
    for dim in model["dimensions"]:
        dim_table_name = f"{catalog}.{schema}.{dim['name']}"

        dim_columns_sql = []
        for col in dim["columns"]:

            if isinstance(col, dict):
                col_name = col["column"]
                col_type = map_databricks_type(col.get("type", "STRING"))
            else:
                col_name = col
                col_type = "STRING"

            dim_columns_sql.append(f"{col_name} {col_type}")

        dim_sql = f"""
        CREATE TABLE IF NOT EXISTS {dim_table_name} (
            {', '.join(dim_columns_sql)}
        )
        """

        print(dim_sql)
        execute_sql(dim_sql)

    print(" Deployment completed!")

