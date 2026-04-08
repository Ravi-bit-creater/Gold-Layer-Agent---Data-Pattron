import re
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from metadata import DATABRICKS_HOSTNAME, DATABRICKS_ACCESS_TOKEN, fetch_metadata_grouped

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME")

client = OpenAI(
    api_key=DATABRICKS_ACCESS_TOKEN,
    base_url=f"https://{DATABRICKS_HOSTNAME}/serving-endpoints"
)

def analyze_schema(metadata):
    schema = []

    for table, details in metadata.items():
        for col in details["columns"]:
            schema.append({
                "table": table,
                "column": col["column"],
                "type": col["type"],
                "role": col["role"]
            })

    return schema


def build_schema_prompt(schema):
    return f"""
    You are a senior data modeler.

    Given this schema:

    {schema}

    TASKS:
    1. Select EXACTLY ONE fact table
       - Must contain MOST measures
       - Must contain foreign keys

    2. All other tables MUST be dimension tables

    3. Build relationships:
       - Use foreign_key → primary_key mapping

    STRICT RULES:
    - ONLY ONE fact table allowed
    - Fact table must contain measures
    - Dimension tables must NOT contain measures
    - Do NOT invent tables or columns
    - Use only given schema
    - Every relationship must have valid join_key

    OUTPUT FORMAT:
    {{
      "fact_tables": ["ONLY_ONE_TABLE"],
      "dimension_tables": [],
      "relationships": [
        {{
          "fact_table": "",
          "dimension_table": "",
          "join_key": ""
        }}
      ]
    }}

    Return ONLY JSON.
    """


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


def extract_json(text):
    try:
        # Find JSON block
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            return match.group(0)
        return None
    except:
        return None


def pick_best_fact(metadata):
    best_table = None
    best_score = -1

    for table, details in metadata.items():
        columns = details["columns"]

        measures = [c for c in columns if c["role"] == "measure"]
        fks = [c for c in columns if c["role"] == "foreign_key"]

        score = len(measures) * 2 + len(fks)

        # ❗ Penalize child tables
        if "payment" in table.lower():
            score -= 2

        # ❗ Boost main business tables
        if any(x in table.lower() for x in ["order", "sales", "transaction"]):
            score += 3

        if score > best_score:
            best_score = score
            best_table = table

    return best_table



def validate_model(output, metadata):
    # Ensure only ONE fact table
    if len(output.get("fact_tables", [])) > 1:
        output["fact_tables"] = [output["fact_tables"][0]]

    # If no fact table, pick best
    if not output.get("fact_tables"):
        output["fact_tables"] = [pick_best_fact(metadata)]

    fact = output["fact_tables"][0]

    # Ensure all others are dimensions
    all_tables = set(metadata.keys())
    output["dimension_tables"] = list(all_tables - {fact})

    # Clean relationships
    valid_relationships = []

    for rel in output.get("relationships", []):
        if (
            rel.get("fact_table") == fact and
            rel.get("dimension_table") in output["dimension_tables"] and
            rel.get("join_key")
        ):
            valid_relationships.append(rel)

    output["relationships"] = valid_relationships

    return output

def data_modeling_agent(metadata):
    print("\nStep 2: Building data model...")

    schema = analyze_schema(metadata)
    prompt = build_schema_prompt(schema)

    result = call_llm(prompt)

    try:
        json_str = extract_json(result)

        if not json_str:
            raise ValueError("No JSON found in LLM response")

        output = json.loads(json_str)

        best_fact = pick_best_fact(metadata)
        if best_fact:
            output["fact_tables"] = [best_fact]

        output = validate_model(output, metadata)

        print("Data model ready")
        return output

    except Exception as e:
        print("Error:", e)
        print(result)
        return None