import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from metadata import DATABRICKS_HOSTNAME, DATABRICKS_ACCESS_TOKEN

load_dotenv()

MODEL_ENDPOINT = os.getenv("MODEL_NAME")

client = OpenAI(
    api_key=DATABRICKS_ACCESS_TOKEN,
    base_url=f"https://{DATABRICKS_HOSTNAME}/serving-endpoints"
)

def extract_json(content: str) -> str:
    start = content.find("{")
    end = content.rfind("}")
    return content[start:end+1]


def create_light_metadata(metadata: dict) -> dict:
    light = {}

    for table, details in metadata.items():
        light[table] = [
            {
                "column": col["column"],
                "type": col["type"],
                "description": col["description"]
            }
            for col in details.get("columns", [])
        ]

    return light

    

def simplify_table_name(full_name: str) -> str:
    """
    Convert long table names into clean fact_/dim_ format
    """

    name = full_name.split(".")[-1]  # remove catalog.schema

    # FACT table detection
    if any(keyword in name.lower() for keyword in ["sales", "transaction", "fact", "order"]):
        return f"fact_{extract_core_name(name)}"

    # DIMENSION table detection
    return f"dim_{extract_core_name(name)}"


def extract_core_name(name: str) -> str:
    """
    Extract meaningful short name
    """
    words = name.lower().replace("_dataset", "").replace("_staging", "").split("_")

    # remove noise words
    ignore = {"dataset", "staging", "table", "data", "rows"}
    words = [w for w in words if w not in ignore and not w.isdigit()]

    return words[0] if len(words) == 1 else "_".join(words[:2])

def build_prompt(metadata: dict) -> str:
    return f"""
    You are a senior data warehouse architect specialized in Kimball Star Schema modeling.

    ### INPUT METADATA:
    {json.dumps(metadata, indent=2)}

    ### TASK:
    Classify tables into FACT and DIMENSION and define relationships.

    ### STRICT STAR SCHEMA RULES:
    1. RELATIONSHIP DIRECTION: 
       - The FACT table must contain the Foreign Keys (FKs).
       - Dimension tables should contain their own Primary Key (PK).
       - Example: 'fact_orders' should have 'payment_id', NOT 'dim_payments' having 'order_id'.

    2. FACT TABLE:
       - Contains transactional metrics (measures) and FKs to dimensions.
       - Tables like 'orders' or 'transactions' are always FACT.

    3. DIMENSION TABLE:
       - Contains descriptive attributes.
       - Tables like 'payments', 'shipments', 'customers', and 'products' are DIMENSIONS.

    4. JOINS:
       - Must follow the format: "fact_table.foreign_key_id" -> "dim_table.primary_key_id".

    ### OUTPUT FORMAT (STRICT JSON ONLY):
    {{
    "fact_tables": ["table_name"],
    "dimension_tables": ["table_name"],
    "measures": {{ "table_name": ["col1"] }},
    "primary_keys": {{ "table_name": ["pk_col"] }},
    "foreign_keys": {{ "fact_table_name": ["fk_col1", "fk_col2"] }},
    "joins": [
        {{"left": "fact_table.fk_col", "right": "dim_table.pk_col"}}
    ]
    }}

    DO NOT include 'order_id' as a foreign key inside a dimension table.
    Return ONLY JSON.
    """

def classify_data_model(metadata: dict) -> dict:

    if not MODEL_ENDPOINT:
        raise ValueError("MODEL_NAME is not set in .env")

    light_metadata = create_light_metadata(metadata)
    prompt = build_prompt(light_metadata)

    response = client.chat.completions.create(
        model=MODEL_ENDPOINT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )

    content = response.choices[0].message.content.strip()

    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()

    clean = extract_json(content)
    return json.loads(clean)


def fix_foreign_keys_with_metadata(model_json, metadata):

    corrected = {}

    for table, fks in model_json.get("foreign_keys", {}).items():

        if table not in metadata:
            continue

        actual_cols = {
            c["column"] for c in metadata[table]["columns"]
        }

        corrected[table] = [
            fk for fk in fks if fk in actual_cols
        ]

    model_json["foreign_keys"] = corrected
    return model_json


def fix_joins_with_metadata(model_json, metadata):

    valid_joins = []

    for j in model_json.get("joins", []):

        try:
            left_table, left_col = j["left"].split(".")
            right_table, right_col = j["right"].split(".")

            left_cols = {
                c["column"] for c in metadata[left_table]["columns"]
            }

            right_cols = {
                c["column"] for c in metadata[right_table]["columns"]
            }

            if left_col in left_cols and right_col in right_cols:
                valid_joins.append(j)

        except:
            continue

    model_json["joins"] = valid_joins
    return model_json



def normalize_model_output(model_json: dict) -> dict:
    fact_tables = model_json.get("fact_tables", [])
    dim_tables = model_json.get("dimension_tables", [])

    # Ensure single fact rule
    if len(fact_tables) > 1:
        main_fact = fact_tables[0]
        dim_tables.extend(fact_tables[1:])
        fact_tables = [main_fact]

    table_mapping = {}
    for table in fact_tables:
        table_mapping[table] = f"fact_{extract_core_name(table.split('.')[-1])}"
    for table in dim_tables:
        table_mapping[table] = f"dim_{extract_core_name(table.split('.')[-1])}"

    normalized = {
        "fact_tables": [table_mapping[t] for t in fact_tables],
        "dimension_tables": [table_mapping[t] for t in dim_tables],
        "measures": {},
        "primary_keys": {},
        "foreign_keys": {},
        "joins": []
    }

    # Normalize Primary Keys 
    for table, cols in model_json.get("primary_keys", {}).items():
        if table in table_mapping:
            normalized["primary_keys"][table_mapping[table]] = cols

    # Normalize Foreign Keys (Only allow FKs on Fact tables) 
    for table, cols in model_json.get("foreign_keys", {}).items():
        if table in table_mapping:
            new_name = table_mapping[table]
            if new_name.startswith("fact_"):
                normalized["foreign_keys"][new_name] = cols

    # Normalize and Validate Joins 
    for j in model_json.get("joins", []):
        left_raw = j.get("left", "")
        right_raw = j.get("right", "")
        
        left_table = left_raw.split(".")[0]
        right_table = right_raw.split(".")[0]

        if left_table in table_mapping and right_table in table_mapping:
            norm_left_table = table_mapping[left_table]
            norm_right_table = table_mapping[right_table]

            # Enforce Fact on Left, Dim on Right for consistency 
            if norm_left_table.startswith("fact_") and norm_right_table.startswith("dim_"):
                normalized["joins"].append({
                    "left": f"{norm_left_table}.{left_raw.split('.')[-1]}",
                    "right": f"{norm_right_table}.{right_raw.split('.')[-1]}"
                })
            elif norm_right_table.startswith("fact_") and norm_left_table.startswith("dim_"):
                normalized["joins"].append({
                    "left": f"{norm_right_table}.{right_raw.split('.')[-1]}",
                    "right": f"{norm_left_table}.{left_raw.split('.')[-1]}"
                })

    return normalized