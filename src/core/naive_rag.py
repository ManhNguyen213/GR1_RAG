import os
import time
import json
import chromadb
from src.core.base import BaseRAGSystem
from src.config import INDEX_DIR, LOGS_DIR, LLM_GENERATION_MODEL, NAIVE_CHUNK_SIZE, NAIVE_CHUNK_OVERLAP, NAIVE_TOP_K
from src.utils.embedding_helper import EmbeddingHelper
from src.utils.ollama_client import OllamaClient

def split_text_chunks(text: str, chunk_size: int, overlap: int) -> list:
    """
    Split text into chunks of roughly chunk_size characters with given overlap,
    aligning with space boundaries when possible.
    """
    chunks = []
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        # Try to align end to space boundary if not at the end of the text
        if end < text_len:
            space_idx = text.rfind(' ', start, end)
            if space_idx > start:
                end = space_idx
                
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - overlap
        if start >= text_len - overlap:
            break
            
    return chunks

class NaiveRAGSystem(BaseRAGSystem):
    def __init__(self, index_path=None):
        self.index_path = index_path or os.path.join(INDEX_DIR, "naive_db")
        self.chroma_client = chromadb.PersistentClient(path=self.index_path)
        self.collection_name = "wikipedia_ai_ml"
        # Get collection, or create if not exists
        try:
            self.collection = self.chroma_client.get_collection(name=self.collection_name)
        except Exception:
            self.collection = self.chroma_client.create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})
            
        self.embedding_helper = EmbeddingHelper()
        self.ollama_client = OllamaClient()
        self.log_file = os.path.join(LOGS_DIR, "naive_retrieval.jsonl")

    def build_index(self, corpus_path: str):
        """
        Reads files from corpus_path, chunks them, generates BGE-M3 embeddings,
        and saves them to the persistent ChromaDB collection.
        """
        print(f"Building index from corpus path: {corpus_path}...")
        
        # Clear existing elements in collection
        try:
            self.chroma_client.delete_collection(name=self.collection_name)
            self.collection = self.chroma_client.create_collection(name=self.collection_name, metadata={"hnsw:space": "cosine"})
        except Exception:
            pass

        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus path {corpus_path} does not exist.")

        documents_processed = 0
        total_chunks = 0

        for filename in os.listdir(corpus_path):
            if filename.endswith(".txt"):
                filepath = os.path.join(corpus_path, filename)
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                # Chunking (converting character count based chunks, e.g. 1500 chars corresponding to ~512 tokens)
                char_chunk_size = NAIVE_CHUNK_SIZE * 3  # Roughly 3 characters per token
                char_overlap = NAIVE_CHUNK_OVERLAP * 3
                chunks = split_text_chunks(content, char_chunk_size, char_overlap)

                if not chunks:
                    continue

                # Generate embeddings for the chunks
                embeddings = self.embedding_helper.get_embeddings(chunks)
                
                # Metadata and IDs
                metadatas = [{"source": filename, "chunk_index": i} for i in range(len(chunks))]
                ids = [f"{filename}_chunk_{i}" for i in range(len(chunks))]

                # Add to collection
                self.collection.add(
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                    ids=ids
                )
                
                documents_processed += 1
                total_chunks += len(chunks)
                print(f"Indexed {filename}: split into {len(chunks)} chunks.")

        print(f"Index built successfully. Processed {documents_processed} files, indexed {total_chunks} chunks.")

    def retrieve_and_generate(self, question: str, question_id: int = None) -> dict:
        """
        Queries the Chroma index, constructs the prompt context, generates answer,
        logs to JSONL, and returns the response details.
        """
        start_time = time.time()
        
        # 1. Embed query
        query_vector = self.embedding_helper.get_embedding(question)
        
        # 2. Query vector database
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=NAIVE_TOP_K
        )
        
        # 3. Format context
        retrieved_contexts = []
        context_texts = []
        
        if results and results.get("documents") and len(results["documents"]) > 0:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
            
            for doc_text, meta in zip(documents, metadatas):
                source = meta.get("source", "unknown")
                retrieved_contexts.append({
                    "source": source,
                    "text": doc_text
                })
                context_texts.append(f"Context from {source}:\n{doc_text}\n---")
                
        context_str = "\n".join(context_texts)
        
        # 4. Generate answer via Ollama
        system_prompt = (
            "You are a helpful AI assistant. Answer the user query strictly using the provided context. "
            "If the context does not contain the answer, say that you cannot find the answer in the provided documents. "
            "Be concise and factually correct."
        )
        user_prompt = f"Context:\n{context_str}\n\nUser Query: {question}"
        
        generated_answer = self.ollama_client.chat(
            model=LLM_GENERATION_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0
        )
        
        latency = time.time() - start_time
        
        # 5. Save detailed retrieval log
        log_entry = {
            "question_id": question_id,
            "question": question,
            "retrieved_contexts": retrieved_contexts,
            "generated_answer": generated_answer,
            "latency_seconds": latency
        }
        
        with open(self.log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry) + "\n")
            
        return {
            "question_id": question_id,
            "question": question,
            "retrieved_contexts": retrieved_contexts,
            "generated_answer": generated_answer,
            "latency_seconds": latency
        }

# Alias for backwards compatibility
NaiveRAG = NaiveRAGSystem
