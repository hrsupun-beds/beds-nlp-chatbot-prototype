import os
from datasets import load_dataset
import pandas as pd


# === Parameters ===
DATASET_HUGGINFACE_ID = "Malikeh1375/medical-question-answering-datasets"
config_name = "medical_meadow_wikidoc_patient_information"
BASE_FILE_PATH = "./base_data_directory/"
FILE_NAME = "complete_bulk-QnA_dataset.csv"
csv_filename = os.path.join(BASE_FILE_PATH, FILE_NAME)

def upload_parent_file():
    # Retrieve huggingface dataset
    complete_set = load_dataset(DATASET_HUGGINFACE_ID, config_name)
    # extract train data
    train_data = complete_set["train"]
    # Save to CSV
    df = pd.DataFrame(train_data)
    df.to_csv(csv_filename, index=False, encoding='utf-8')
    print(f"Dataset successfully saved at directory as --> {csv_filename}")


if os.path.exists(csv_filename):
    print(f"File already exists in directory --> {csv_filename}")
else:
    upload_parent_file()


