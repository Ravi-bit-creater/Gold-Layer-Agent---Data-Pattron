import json
from metadata import (
    get_connection
)

# -------------------------------
# USER APPROVAL
# -------------------------------
def get_user_approval(model):
    print("\n📊 Proposed Data Model:\n")
    print(json.dumps(model, indent=2))

    choice = input("\nDo you want to create Gold tables? (y/n): ")
    return choice.lower() == "y"


# -------------------------------
# GENERATE GOLD SQL (FACT + DIM)
# -------------------------------
def generate_gold_sql(model, metadata, gold_schema):
    sql_list = []


    fact_table = model["fact_tables"][0]
    fact_name = fact_table.split('.')[-1]

    # -------------------------------
    # FACT TABLE (ONLY PK + FK + MEASURES)
    # -------------------------------
    fact_cols = []
    for col in metadata[fact_table]["columns"]:
        if col["role"] in ["primary_key", "foreign_key", "measure"]:
            fact_cols.append(col["column"])

    fact_cols_str = ",\n    ".join([f"f.{c}" for c in fact_cols])

    fact_sql = f"""
        CREATE TABLE {gold_schema}.fact_{fact_name} AS
        SELECT
            {fact_cols_str}
        FROM {fact_table} f
        """
    sql_list.append(fact_sql)

    # -------------------------------
    # DIM TABLES (NO MEASURES)
    # -------------------------------
    for dim in model["dimension_tables"]:
        dim_name = dim.split('.')[-1]

        dim_cols = []
        for col in metadata[dim]["columns"]:
            if col["role"] != "measure":
                dim_cols.append(col["column"])

        dim_cols_str = ",\n    ".join(dim_cols)

        dim_sql = f"""
CREATE TABLE {gold_schema}.dim_{dim_name} AS
SELECT DISTINCT
    {dim_cols_str}
FROM {dim}
"""
        sql_list.append(dim_sql)

    return sql_list


# -------------------------------
# EXECUTE SQL
# -------------------------------
def execute_sql_list(conn, sql_list):
    cursor = conn.cursor() 

    try:
        cursor.execute(f"USE CATALOG {catalog}")
        
        for query in sql_list:
            print("\nExecuting:\n", query)
            cursor.execute(query)

        print("\nAll Gold tables created successfully!")

    finally:
        cursor.close()

# -------------------------------
# MAIN FUNCTION
# -------------------------------
def create_gold_layer(model, metadata):
    print("\nGold Layer Creation Started")

    if not get_user_approval(model):
        print("Operation cancelled by user")
        return

    conn = get_connection()

    gold_schema = input("\nEnter Gold Schema Name (e.g., gold): ")
    catalog = input("Enter catalog name: ")

    try:
        cursor = conn.cursor()

        # Set catalog FIRST
        cursor.execute(f"USE CATALOG {catalog}")

        # Create schema in correct catalog
        cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {gold_schema}")
        cursor.close()

        # Generate SQL
        sql_list = generate_gold_sql(model, metadata, gold_schema)

        # Execute SQL
        execute_sql_list(conn, sql_list)

    finally:
        conn.close()