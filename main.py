import os
import re
import uuid
import torch
import numpy as np
import json
import urllib.request
from transformers import AutoTokenizer, AutoModel


def read_and_chunk(directory_path, tokenizer, chunk_size=200):
    para_separator = "\n\n"
    separator = " "
    documents = {}

    if not os.path.exists(directory_path):
        print(f"Directory {directory_path} does not exist")
        return documents

    for filename in os.listdir(directory_path):
        file_path = os.path.join(directory_path, filename)
        if not os.path.isfile(file_path):
            continue

        base = os.path.basename(file_path)
        sku = os.path.splitext(base)[0]

        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()

        paragraphs = re.split(para_separator, text)
        all_words = []
        for p in paragraphs:
            all_words.extend(p.split(separator))

        current_chunk_str = ""
        chunks = []

        for word in all_words:
            if not word:
                continue

            if current_chunk_str:
                new_chunk = current_chunk_str + separator + word
            else:
                new_chunk = word

            if len(tokenizer.tokenize(new_chunk)) <= chunk_size:
                current_chunk_str = new_chunk
            else:
                if current_chunk_str:
                    chunks.append(current_chunk_str)
                current_chunk_str = word

                single_token_count = len(tokenizer.tokenize(word))
                if single_token_count > chunk_size:
                    print(f"  Warning: word '{word[:50]}...' ({single_token_count} tokens) exceeds chunk_size {chunk_size}, adding as-is")
                    chunks.append(word)
                    current_chunk_str = ""

        if current_chunk_str:
            chunks.append(current_chunk_str)

        chunk_dict = {}
        for chunk_text in chunks:
            chunk_id = str(uuid.uuid4())
            chunk_dict[chunk_id] = {"text": chunk_text}

        documents[sku] = chunk_dict

    return documents


def map_document_embeddings(documents, tokenizer, model):
    mapped_document_db = {}
    for doc_id, dict_content in documents.items():
        mapped_embeddings = {}
        for content_id, text_content in dict_content.items():
            text = text_content.get("text")
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                embeddings = model(**inputs).last_hidden_state.mean(dim=1).squeeze(0).tolist()
            mapped_embeddings[content_id] = embeddings
        mapped_document_db[doc_id] = mapped_embeddings
    return mapped_document_db


def compute_embeddings(query, tokenizer, model):
    query_inputs = tokenizer(query, return_tensors="pt", padding=True, truncation=True)
    query_embeddings = model(**query_inputs).last_hidden_state.mean(dim=1).squeeze(0)
    return query_embeddings.tolist()


def calculate_cosine_similarity_score(query_embeddings, chunk_embeddings):
    normalized_query = np.linalg.norm(query_embeddings)
    normalized_embeddings = np.linalg.norm(chunk_embeddings)
    if normalized_embeddings == 0 or normalized_query == 0:
        return 0
    return np.dot(chunk_embeddings, query_embeddings) / (normalized_embeddings * normalized_query)


def retrieve_top_k_scores(query_embeddings, mapped_document_db, top_k):
    scores = {}
    for doc_id, chunk_dict in mapped_document_db.items():
        for chunk_id, chunk_embeddings in chunk_dict.items():
            chunk_embeddings = np.array(chunk_embeddings)
            score = calculate_cosine_similarity_score(query_embeddings, chunk_embeddings)
            scores[(doc_id, chunk_id)] = score

    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_scores[:top_k]


def retrieve_top_results(sorted_scores):
    top_results = []
    for (doc_id, chunk_id), score in sorted_scores:
        top_results.append((doc_id, chunk_id, score))
    return top_results


def save_json(path, data):
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)


def read_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def generate_with_ollama(prompt, model="tinyllama", url="http://localhost:11434"):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"{url}/api/generate", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read())
    return result.get("response", "")


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    directory_path = os.path.join(script_dir, "..", "sample_data")
    model_name = "BAAI/bge-small-en-v1.5"
    chunk_size = 200
    top_k = 2
    ollama_model = "tinyllama"
    ollama_url = "http://localhost:11434"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    print("Reading and chunking documents...")
    documents = read_and_chunk(directory_path, tokenizer, chunk_size)
    if not documents:
        print(f"No documents found in {directory_path}. Create a ./sample_data directory with text files.")
        return

    save_json("doc_store.json", documents)
    print(f"Processed {len(documents)} documents")

    print("Computing embeddings...")
    mapped_db = map_document_embeddings(documents, tokenizer, model)
    save_json("vector_store.json", mapped_db)

    print("\nReady for queries. Type 'exit', 'quit', or 'stop' to end.\n")
    while True:
        query = input("Enter your query: ")
        if query.lower() in ("exit", "quit", "stop"):
            print("Goodbye!")
            break
        if not query.strip():
            continue

        print("Searching for relevant context...")
        query_embeddings = compute_embeddings(query, tokenizer, model)
        sorted_scores = retrieve_top_k_scores(query_embeddings, mapped_db, top_k)
        top_results = retrieve_top_results(sorted_scores)

        context_parts = []
        print("\nTop results:")
        for doc_id, chunk_id, score in top_results:
            chunk_text = documents[doc_id][chunk_id]["text"]
            context_parts.append(chunk_text)
            print(f"  Doc: {doc_id} | Chunk: {chunk_id} | Score: {score:.4f}")
            print(f"  Content: {chunk_text[:200]}...")

        context = "\n\n".join(context_parts)
        prompt = f"""Use the following context to answer the question at the end.

Context:
{context}

Question: {query}

Answer:"""
        print("\n--- Generating answer with Ollama ---")
        answer = generate_with_ollama(prompt, ollama_model, ollama_url)
        print(f"\nAnswer:\n{answer}\n")



if __name__ == "__main__":
    main()
