import pandas as pd
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import faiss #always keep after the AutoModelForSeq2SeqLM (practically failed at my works)
import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import pickle
import re
from nltk.tokenize import sent_tokenize


INPUT_FILE_PATH = "./customized_data_directory/mosquitoe_cardio_disease_dataset.csv"
VECTOR_STORE_PATH = "./vector_store_directory/"
INDEX_FILENAME = "disease_QnA_knowledge_base.index"
METADATA_FILENAME = "dataframe-metadata.pkl"

MAX_CHARS = 400

RED = "\033[91m"
ORANGE = "\033[38;5;208m"
GREEN = "\033[92m"
RESET = "\033[0m"
BLUE = "\033[94m"

PARAPHRASE_MODEL = "google/flan-t5-small"
print(f"Initializing paraphrase model...[{PARAPHRASE_MODEL}]")
tokenizer = AutoTokenizer.from_pretrained(PARAPHRASE_MODEL)
model_paraphrase = AutoModelForSeq2SeqLM.from_pretrained(PARAPHRASE_MODEL)

#Initialize the model for embedding
# in here used all-MiniLM-L6-v2
print("Initializing embedding model...[all-MiniLM-L6-v2]")
model = SentenceTransformer('all-MiniLM-L6-v2')

'''
The purpose of this function is to combine the input and output 
data into a single text block for indexing.
'''
def combined_text_arr(df):
    print("Combining input and output for indexing...")
    combined_texts = []
    for _, row in df.iterrows():  # exclude header and process
        text_block = f"Question: {row['input']} Answer: {row['output']}"
        # text_block = str(row["input"])
        combined_texts.append(text_block)
    print("Completed combining...")
    return combined_texts

'''
Get chunked sentences
'''
def get_chunked_sentences(clean_answer):

    if len(clean_answer) <= MAX_CHARS:
        chunks = [clean_answer]
        return chunks
    else:
        sentences = sent_tokenize(clean_answer)
        chunks = []
        current_chunk = ""
        for sentence in sentences:
            candidate = (
                current_chunk + " " + sentence
                if current_chunk
                else sentence
            )
            if len(candidate) <= MAX_CHARS:
                current_chunk = candidate
            else:
                if current_chunk:
                    chunks.append(current_chunk)

                current_chunk = sentence

        # Add remaining chunk
        if current_chunk:
            chunks.append(current_chunk)

        return chunks


'''
[Answer chunking]
When the answer samples are lengthier and contains more paragraphs, 
we can use the below function to split the text into smaller chunks.
'''
def split_answers_into_chunks(df):
    chunked_metadata = []
    chunked_texts = []
    for _, row in df.iterrows():
        question = str(row['input'])
        full_answer = str(row['output'])
        clean_answer = re.sub(r'\s+', ' ', full_answer).strip()

        chucked_sentences = get_chunked_sentences(clean_answer)
        for chunk in chucked_sentences:
            text_to_index = f"Question: {question} Answer: {chunk}"
            chunked_texts.append(text_to_index)
            chunked_metadata.append({
                "input": question,
                "output": chunk,
                "main_output": full_answer
            })

    return chunked_texts, chunked_metadata


def augment_text(question):
    prompt = (
        "Paraphrase the following medical question while preserving "
        f"its original meaning: {question}"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=256
    )

    outputs = model_paraphrase.generate(
        **inputs,
        max_new_tokens=512,
        num_beams=5,
        do_sample=False
    )

    return tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

def is_valid_paraphrase(original, augmented, threshold=0.75):

    embeddings = model.encode(
        [original, augmented],
        convert_to_tensor=True
    )

    similarity = cos_sim(
        embeddings[0],
        embeddings[1]
    ).item()
    #print(f"similarity value --> {similarity}")
    return similarity >= threshold

'''
[Augmentation - Apply Pharaphased Questions to Document Answers}
'''
def apply_paraphased_question_answer_pairs(combined_texts, df,metadata):

    for _, row in df.iterrows():
        question = str(row['input'])
        answer = str(row['output'])
        full_answer = str(row['main_output'])

        augmented_question = augment_text(question)
        if question.lower() != augmented_question.lower() and is_valid_paraphrase(question, augmented_question):
            text_to_index = f"Question: {augmented_question} Answer: {answer}"
            combined_texts.append(text_to_index)
            metadata.append({
                "input": augmented_question,
                "output": answer,
                "main_output": full_answer
            })
    return combined_texts, metadata






# load the pre-organized dataset
if not os.path.exists(INPUT_FILE_PATH):
    raise FileNotFoundError(f"Error occured: {INPUT_FILE_PATH} not found.")

df = pd.read_csv(INPUT_FILE_PATH)
print(f"{RED}Successfully loaded the original dataset to DataFrame... original_raws={len(df)}{RESET}")

combined_text_chunks, chunked_metadata = split_answers_into_chunks(df)

combined_texts = combined_text_chunks
df = pd.DataFrame(chunked_metadata)
print(f"{ORANGE}Successfully reorganized and loaded the chunked answer dataset to DataFrame... rows={len(df)}{RESET}")

print("Please wait... paraphrasing may take some time")
combined_texts, chunked_metadata2 = apply_paraphased_question_answer_pairs(combined_texts,df,chunked_metadata)
df = pd.DataFrame(chunked_metadata2)
print(f"{GREEN}Successfully inserted the paraphrased question to dataset to DataFrame... rows={len(df)}{RESET}")


print("Generating embeddings...")
embeddings = model.encode(combined_texts, show_progress_bar=True)
embeddings_array = np.array(embeddings).astype('float32')
print("Embeddings...completed")

print("Initializing FAISS vector store...")
dimension = embeddings_array.shape[1]
index = faiss.IndexFlatL2(dimension) # L2 distance to similarity search
index.add(embeddings_array)
print("Embedded array included in FAISS vector store.")

# save the FAISS index and DataFrame metadata
print("Saving FAISS index and metadata...")
index_path = os.path.join(VECTOR_STORE_PATH, INDEX_FILENAME)
dataframe_meta_path = os.path.join(VECTOR_STORE_PATH, METADATA_FILENAME)

faiss.write_index(index, index_path)
with open(dataframe_meta_path, 'wb') as f:
    pickle.dump(df.to_dict('records'), f)
print("FAISS index and DataFrame metadata saved successfully.")

print("Success FAISS vector store creation...")
print("Index path as --> ", index_path)
print("Metadata path as --> ", dataframe_meta_path)
print("All done!")

