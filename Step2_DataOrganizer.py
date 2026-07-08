import pandas as pd
import os


def read_parent_csv():
    BASE_FILE_PATH = "./base_data_directory/"
    FILE_NAME = "complete_bulk-QnA_dataset.csv"
    csv_filename = os.path.join(BASE_FILE_PATH, FILE_NAME)
    return pd.read_csv(csv_filename)

def upload_customized_data_file(finalized_dataframe):
    CUSTOM_FILE_PATH = "./customized_data_directory/"
    CUSTOM_FILE_NAME = "mosquitoe_cardio_disease_dataset.csv"
    custom_csv_filename = os.path.join(CUSTOM_FILE_PATH, CUSTOM_FILE_NAME)
    # Save to CSV
    finalized_dataframe.to_csv(custom_csv_filename, index=False, encoding='utf-8')
    print(f"Filtered dataset successfully saved at directory as --> {custom_csv_filename}")



# load parent csv
df = read_parent_csv()

# dengue_sample = 'dengue'
mosquitoe_virus_keywords = ['dengue', 'dengue fever', 'dengue virus', 'dengue hemorrhagic fever',
            'chikungunya', 'chikungunya virus', 'chikungunya hemorrhagic fever',
            'malaria', 'yellow fever', 'zika', 'zika virus', 'zika hemorrhagic fever']

cardio_disease_keywords = ['cardiovascular', 'heart', 'cardiac', 'cardiac amyloidosis', 'chest',
                  'bypass', 'stent', 'coronary']

# df_filtered = df[df['input'].str.contains(dengue_sample, na=False)]
# print(df_filtered.head())

# dataset preperation with mosquitoe_viruses and cardio_disease
matched_data = []

for tupple in df.itertuples():
    instruction = tupple.instruction
    input_text = tupple.input
    output_text = tupple.output
    if any(word in input_text.lower() for word in mosquitoe_virus_keywords):
        # print(input_text, '|', output_text[:10])
        matched_data.append({
            'instruction': instruction,
            'input': input_text,
            'output': output_text
        })
    elif any(word in input_text.lower() for word in cardio_disease_keywords):
        # print(input_text, '|', output_text[:10])
        matched_data.append({
            'instruction': instruction,
            'input': input_text,
            'output': output_text
        })

finalized_dataframe = pd.DataFrame(matched_data)
print("Document count would be\n",finalized_dataframe.count())
upload_customized_data_file(finalized_dataframe)



