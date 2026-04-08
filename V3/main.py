import json
import os
from metadata import fetch_metadata_grouped
from data_model import (
    data_modeling_agent, normalize_model, deploy_to_databricks, get_user_approval, data_understanding_agent
)

if __name__ == "__main__":

    CATALOG = input("Enter the catalog name: ")
    SCHEMA = input("Enter the schema name: ")

    print("---- Fetching metadata from Databricks ----")

    metadata = fetch_metadata_grouped(CATALOG, SCHEMA)

    # =============================
    # Create folders
    # =============================
    metadata_path = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Meta Data"
    model_path = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Model Output"

    os.makedirs(metadata_path, exist_ok=True)
    os.makedirs(model_path, exist_ok=True)

    safe_catalog = CATALOG.replace(" ", "_")
    safe_schema = SCHEMA.replace(" ", "_")

    # =============================
    # Save Metadata
    # =============================
    metadata_file = os.path.join(
        metadata_path,
        f"{safe_catalog}_{safe_schema}_metadata.json"
    )

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"Metadata saved")

    # =============================
    # Data Modeling
    # =============================
    print("\n---- Building Data Model ----")


    model = data_modeling_agent(metadata)

    if model:
        model = normalize_model(model)
    else:
        print("Model generation failed")
        exit()

    # =============================
    # Save Model
    # =============================
    model_file = os.path.join(
        model_path,
        f"{safe_catalog}_{safe_schema}_model.json"
    )

    with open(model_file, "w") as f:
        json.dump(model, f, indent=2)

    print(f"Model saved")

    # Step 5: Save
    with open(model_file, "w") as f:
        json.dump(model, f, indent=2)

    # Step 6: Approval
    approval = get_user_approval(model)

    if approval == "yes":
        schema_to_store = input("Enter the schema to store: ")
        deploy_to_databricks(model, CATALOG, schema_to_store)
    else:
        print("Rejected")