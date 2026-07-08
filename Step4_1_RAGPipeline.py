import os
import pickle
import time

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import faiss #always keep after the AutoModelForSeq2SeqLM (practically failed at my works)
from sentence_transformers import SentenceTransformer
from evaluate import load
import asyncio
import threading
from collections import Counter
import re

VECTOR_STORE_PATH = "./vector_store_directory/"
INDEX_FILENAME = "disease_QnA_knowledge_base.index"
METADATA_FILENAME = "dataframe-metadata.pkl"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "google/flan-t5-small"
ANSWER_MODE = "generated"
MAX_NEW_TOKENS = 200
MAX_INPUT_LENGTH = 1024
TOP_K_RESULTS = 2

MEDICAL_KEYWORDS = ["dengue", "malaria", "heart", "cardio", "fever", "symptoms", "zika", "virus",
                    "chest", "doctor", "medical", "treatment", "causes", "chikungunya", "coronary",
                    "arrhythmia", "amyloidosis"
                    ]


def load_resources():
    index_path = os.path.join(VECTOR_STORE_PATH, INDEX_FILENAME)
    metadata_path = os.path.join(VECTOR_STORE_PATH, METADATA_FILENAME)

    index = faiss.read_index(index_path)

    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)

    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    llm_resources = None

    if ANSWER_MODE == "generated":

        tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL_NAME)

        generation_model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL_NAME)
        llm_resources = (tokenizer, generation_model)

    return index, metadata, embed_model, llm_resources



def retrieve_context(query, index, metadata, embed_model, k=TOP_K_RESULTS):
    query_vector = embed_model.encode([query]).astype("float32")
    distances, indices = index.search(query_vector, k)

    retrieved_results = []
    for distance, idx in zip(distances[0], indices[0]):
        if 0 <= idx < len(metadata):
            row = metadata[idx].copy()
            row["retrieval_distance"] = float(distance)
            retrieved_results.append(row)

    return retrieved_results


def build_prompt(query, context_list):
    context_text = "\n\n".join(
        f"Question: {item['input']}\nAnswer: {item['output']}"
        for item in context_list
    )

    return f"""
Answer the medical question using only the context below.

Instructions:
- Give a clear and descriptive answer when the context allows.
- Do not add facts outside the context.
- Do not diagnose or prescribe medication.
- If the context is insufficient, say: "I do not have enough information in my context."
- For urgent symptoms, advise seeking medical care.

Context:
{context_text}

Question:
{query}

Answer:
""".strip()


def generate_response(query, context_list, llm_pipeline):
    if not context_list:
        return "Sorry!!!..I do not have enough information in my knowledge base to answer that."

    if ANSWER_MODE == "retrieved":
        return context_list[0]["output"]

    prompt = build_prompt(query, context_list)
    tokenizer, generation_model = llm_pipeline
    print("Parsed prompt as...")
    print(prompt)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH,
    )
    outputs = generation_model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

def normalize_text(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()

def calculate_f1(reference, prediction):
    reference_tokens = normalize_text(reference)
    prediction_tokens = normalize_text(prediction)

    common = Counter(reference_tokens) & Counter(prediction_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(reference_tokens)

    f1 = 2 * precision * recall / (precision + recall)

    return f1

def run_evaluation(context, response):
    asyncio.run(
        calculate_bleu_rouge_f1(
            context,
            response
        )
    )

async def calculate_bleu_rouge_f1(context, response):
    # 1. Load Metrics
    rouge = load("rouge")
    bleu = load("bleu")
    predictions = [response]
    print("\n")

    for index, item in enumerate(context):
        print(f"Calculating ROUGE-L, BLEU and F1-SCORE for context Answer{index+1} -> {item['output']}")
        references = [item['output']]
        rouge_results = rouge.compute(predictions=predictions, references=references)
        bleu_results = bleu.compute(predictions=predictions, references=references)
        print(f"ROUGE-L: {rouge_results['rougeL']:.4f}")
        print(f"BLEU: {bleu_results['bleu']:.4f}")
        print(f"F1-SCORE: {calculate_f1(item['output'], response):.4f}")
        print("*****************\n")



def answer_question(query, index, metadata, embed_model, llm_pipeline):
    start_time = time.time()

    if not is_on_topic(query):
        response = (
            "I am a specialized medical assistant. I can only answer questions "
            "related to mosquito-borne viruses and cardiovascular diseases. "
            "Please ask a relevant question."
        )
        return response, [], round(time.time() - start_time, 2)

    context = retrieve_context(query, index, metadata, embed_model)
    # here can add if FAISS distance > 1.5 validation as guardrails
    response = generate_response(query, context, llm_pipeline)
    latency = round(time.time() - start_time, 2)

    # Run asynchronously due not to provide latancy
    thread = threading.Thread(
        target=run_evaluation,
        args = (context, response)
    )
    thread.start()

    return response, context, latency

def is_on_topic(query):
    return any(word in query.lower() for word in MEDICAL_KEYWORDS)




