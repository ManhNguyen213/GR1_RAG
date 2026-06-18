import os
import time
import json
import re
import chromadb

from src.core.base import BaseRAGSystem
from src.utils.ollama_client import OllamaClient
from src.utils.embedding_helper import EmbeddingHelper
from src.config import (
    LLM_GENERATION_MODEL,
    OLLAMA_URL,
    INDEX_DIR,
    LOGS_DIR,
    NAIVE_CHUNK_SIZE,
    NAIVE_CHUNK_OVERLAP,
    NAIVE_TOP_K
)
from src.core.naive_rag import split_text_chunks


# =========================
# LIGHTWEIGHT ENTITY EXTRACTOR (SAFE MODE)
# =========================
class EntityExtractor:
    """
    Lightweight heuristic-based entity extractor.
    NO runtime LLM to preserve benchmark fairness.
    """

    def extract(self, text: str):
        if not isinstance(text, str) or not text:
            return []

        # Capitalized words as naive entities (excluding very short ones, length >= 3)
        candidates = re.findall(r"\b[A-Z][a-zA-Z0-9\-]{2,}\b", text)

        # Common English capitalized stopwords to filter out
        stopwords = {
            "The", "And", "But", "For", "With", "From", "This", "That", "These", "Those",
            "They", "You", "Your", "Our", "Their", "What", "When", "Where", "Who", "Which",
            "How", "Why", "Are", "Was", "Were", "Been", "Have", "Has", "Had", "Will", "Would",
            "Can", "Could", "Should", "Not", "All", "Any", "Both", "Each", "Few", "More",
            "Most", "Other", "Some", "Such", "Than", "Too", "Very", "One", "Two", "Its",
            "Only", "Into", "Over", "Under", "Then", "Once", "Here", "There", "Both", "First",
            "Second", "Third", "Also", "Thus", "Therefore", "However"
        }

        # Filter candidates: must not be in stopwords, and remove trailing punctuation if any
        filtered = []
        for cand in candidates:
            # Strip potential trailing non-alphanumeric chars
            clean = cand.strip(".,;:!?()[]{}'\"")
            if len(clean) >= 3 and clean not in stopwords:
                filtered.append(clean)

        # Deduplicate while preserving order
        entities = list(dict.fromkeys(filtered))

        # Limit to avoid noise explosion
        return sorted(entities[:20])


# =========================
# LIGHTRAG SYSTEM
# =========================
class LightRAGSystem(BaseRAGSystem):

    def __init__(self, index_path=None):
        self.index_path = index_path or os.path.join(INDEX_DIR, "light_rag_index")

        self.embedding = EmbeddingHelper()
        self.llm = OllamaClient(base_url=OLLAMA_URL)
        self.entity_extractor = EntityExtractor()

        self.client = chromadb.PersistentClient(path=self.index_path)
        self.collection_name = "light_rag_chunks"
        
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except Exception:
            self.collection = self.client.create_collection(
                name=self.collection_name, 
                metadata={"hnsw:space": "cosine"}
            )

        self.log_file = os.path.join(LOGS_DIR, "light_rag_retrieval.jsonl")

    # =========================
    # INDEXING
    # =========================
    def build_index(self, corpus_path: str):
        print(f"Building LightRAG index from corpus path: {corpus_path}...")
        
        # Clear existing elements in collection
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name, 
                metadata={"hnsw:space": "cosine"}
            )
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

                # Enforce identical chunking (fair benchmark comparison)
                chunks = self._chunk_text(content)

                if not chunks:
                    continue

                # Batch generate embeddings for the chunks (matching Naive RAG baseline pattern)
                embeddings = self.embedding.get_embeddings(chunks)
                
                # Extract entities and prepare metadatas/ids
                metadatas = []
                ids = []
                for i, chunk in enumerate(chunks):
                    entities = self.entity_extractor.extract(chunk)
                    metadatas.append({
                        "source": filename,
                        "chunk_index": i,
                        "entities": json.dumps(entities)
                    })
                    ids.append(f"{filename}_chunk_{i}")

                # Add batch to collection
                self.collection.add(
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                    ids=ids
                )
                
                documents_processed += 1
                total_chunks += len(chunks)
                print(f"Indexed {filename}: split into {len(chunks)} chunks and extracted entities.")

        print(f"LightRAG Index built successfully. Processed {documents_processed} files, indexed {total_chunks} chunks.")

    # =========================
    # RETRIEVAL
    # =========================
    def retrieve(self, question: str, k: int = NAIVE_TOP_K):
        q_emb = self.embedding.get_embedding(question)

        # Retrieve more candidates to allow entity re-ranking
        candidate_multiplier = 3
        count = self.collection.count()
        if count == 0:
            return []
            
        n_results = min(k * candidate_multiplier, count)
        if n_results <= 0:
            return []

        results = self.collection.query(
            query_embeddings=[q_emb],
            n_results=n_results
        )

        query_entities = self.entity_extractor.extract(question)
        candidates = []

        if results and results.get("documents") and len(results["documents"]) > 0:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)

            for i in range(len(documents)):
                doc = documents[i]
                meta = metadatas[i]
                
                # Retrieve vector similarity score (1 - distance for cosine)
                vector_sim = 1.0 - distances[i]
                
                chunk_entities = json.loads(meta.get("entities", "[]"))

                # Entity overlap score
                if query_entities:
                    overlap = len(set(query_entities) & set(chunk_entities))
                    overlap_score = overlap / len(query_entities)
                else:
                    overlap_score = 0.0

                # scoring function: S(C_i) = 0.6 * vector_sim + 0.4 * overlap_score
                final_score = 0.6 * vector_sim + 0.4 * overlap_score

                candidates.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "score": final_score
                })

        # Sort by final score
        candidates = sorted(
            candidates,
            key=lambda x: x["score"],
            reverse=True
        )

        # Truncate to match Naive RAG context size
        return candidates[:k]

    # =========================
    # GENERATION
    # =========================
    def _generate(self, question, contexts):
        # Format context text exactly matching Naive RAG for benchmark fairness
        context_texts = []
        for c in contexts:
            source = c.get("source", "unknown")
            doc_text = c.get("text", "")
            context_texts.append(f"Context from {source}:\n{doc_text}\n---")
        context_str = "\n".join(context_texts)

        # System prompt identical to Naive RAG
        system_prompt = (
            "You are a helpful AI assistant. Answer the user query strictly using the provided context. "
            "If the context does not contain the answer, say that you cannot find the answer in the provided documents. "
            "Be concise and factually correct."
        )
        user_prompt = f"Context:\n{context_str}\n\nUser Query: {question}"

        # Chat invocation identical to Naive RAG
        return self.llm.chat(
            model=LLM_GENERATION_MODEL,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0
        )

    # =========================
    # PIPELINE
    # =========================
    def retrieve_and_generate(self, question: str, question_id: int = None):
        start = time.time()
        contexts = self.retrieve(question, k=NAIVE_TOP_K)
        answer = self._generate(question, contexts)
        latency = time.time() - start

        # Standardized output mapping
        retrieved_contexts = [{"source": c["source"], "text": c["text"]} for c in contexts]

        log_entry = {
            "question_id": question_id,
            "question": question,
            "retrieved_contexts": retrieved_contexts,
            "generated_answer": answer,
            "latency_seconds": latency
        }

        # Save query log to light_rag_retrieval.jsonl
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry) + "\n")

        # Conforms to BaseRAGSystem returns and contains all keys expected by run.py
        return {
            "question_id": question_id,
            "question": question,
            "generated_answer": answer,
            "retrieved_contexts": retrieved_contexts,
            "latency_seconds": latency
        }

    # =========================
    # SIMPLE CHUNKER
    # =========================
    def _chunk_text(self, text):
        char_chunk_size = NAIVE_CHUNK_SIZE * 3
        char_overlap = NAIVE_CHUNK_OVERLAP * 3
        return split_text_chunks(text, char_chunk_size, char_overlap)