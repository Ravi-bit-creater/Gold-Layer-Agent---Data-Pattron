import json
from metadata import fetch_metadata_grouped
from dm_builder import data_modeling_agent
import os
from goldtable import create_gold_layer

CATALOG = input("Enter the catalog name: ")
SCHEMA = input("Enter the schema name: ")

if __name__ == "__main__":

    print("----Fetching metadata from Databricks---")

    metadata = fetch_metadata_grouped(CATALOG, SCHEMA)

    # Save metadata
    folder_path = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Meta Data"

    safe_catalog = CATALOG.replace(" ", "_")
    safe_schema = SCHEMA.replace(" ", "_")

    file_path = os.path.join(folder_path, f"{safe_catalog}_{safe_schema}_metadata.json")

    with open(file_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print("--- Metadata saved ---")

    # Data modeling agent
    model_output = data_modeling_agent(metadata)

    if not model_output:
        print("Model generation failed")
        exit()

    # Save model
    model_folder = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Model Output"
    model_path = os.path.join(model_folder, f"{safe_catalog}_{safe_schema}_model.json")

    with open(model_path, "w") as f:
        json.dump(model_output, f, indent=2)

    print("--- Model saved ---")
    create_gold_layer(model_output, metadata)