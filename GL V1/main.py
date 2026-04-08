import json
from metadata import fetch_metadata_grouped
from datamodeling import classify_data_model, normalize_model_output
import os

CATALOG = input("Enter the catalog name: ")
SCHEMA = input("Enter the schema name: ")

if __name__ == "__main__":

    print("----Fetching metadata from Databricks---")

    # STEP 1: Fetch metadata
    metadata = fetch_metadata_grouped(CATALOG, SCHEMA)

    # STEP 2: Save metadata as JSON
    folder_path = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Meta Data"

    # Clean names (avoid spaces or special chars issues)
    safe_catalog = CATALOG.replace(" ", "_")
    safe_schema = SCHEMA.replace(" ", "_")

    # Dynamic file name
    file_name = f"{safe_catalog}_{safe_schema}_metadata.json"
    file_path = os.path.join(folder_path, file_name)

    with open(file_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print(f"--- Metadata saved ---")

    # STEP 3: AI UNDERSTANDING
    print("---- Running AI Modeling Layer ---")

    # Reduce payload
    light_metadata = {
        table: {
            "row_count": details["row_count"],
            "columns": details["columns"]
        }
        for table, details in metadata.items()
    }

    model = classify_data_model(light_metadata)

    # Normalize table names
    model_output = normalize_model_output(model)

    model_folder = r"C://Users//Admin//Documents//Gen AI//Gold Layer agent//Model Output"

    model_file = f"{safe_catalog}_{safe_schema}_model.json"
    model_path = os.path.join(model_folder, model_file)

    with open(model_path, "w") as f:
        json.dump(model_output, f, indent=2)

    print(f"--- Model saved ---")