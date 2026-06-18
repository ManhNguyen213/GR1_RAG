import os
import time
import json
import re
import chromadb
import networkx as nx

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
# LIGHTWEIGHT ENTITY EXTRACTOR (STANDALONE)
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
# GRAPHRAG SYSTEM
# =========================
class GraphRAGSystem(BaseRAGSystem):

    def __init__(self, index_path=None):
        self.index_dir = index_path or os.path.join(INDEX_DIR, "graph_rag_index")
        self.chroma_path = os.path.join(self.index_dir, "chroma")
        self.graph_path = os.path.join(self.index_dir, "graph.json")

        self.embedding = EmbeddingHelper()
        self.llm = OllamaClient(base_url=OLLAMA_URL)
        self.entity_extractor = EntityExtractor()

        # Chroma DB
        self.chroma_client = chromadb.PersistentClient(path=self.chroma_path)
        self.collection_name = "graph_rag_chunks"
        
        try:
            self.collection = self.chroma_client.get_collection(name=self.collection_name)
        except Exception:
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name, 
                metadata={"hnsw:space": "cosine"}
            )

        # NetworkX Graph
        self.graph = nx.Graph()
        self._load_graph()

        self.log_file = os.path.join(LOGS_DIR, "graph_rag_retrieval.jsonl")

    def _load_graph(self):
        """Loads NetworkX graph from persistent JSON link representation."""
        if os.path.exists(self.graph_path):
            try:
                with open(self.graph_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.graph = nx.node_link_graph(data)
                print(f"Loaded existing knowledge graph from {self.graph_path} with {self.graph.number_of_nodes()} nodes.")
            except Exception as e:
                print(f"Error loading knowledge graph from JSON: {e}. Starting with empty graph.")
                self.graph = nx.Graph()
        else:
            self.graph = nx.Graph()

    def _save_graph(self):
        """Saves NetworkX graph to JSON link representation."""
        os.makedirs(self.index_dir, exist_ok=True)
        try:
            data = nx.node_link_data(self.graph)
            with open(self.graph_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(f"Saved knowledge graph to {self.graph_path} with {self.graph.number_of_nodes()} nodes.")
        except Exception as e:
            print(f"Error saving knowledge graph to JSON: {e}")

    # =========================
    # INDEXING
    # =========================
    def build_index(self, corpus_path: str):
        print(f"Building GraphRAG index from corpus path: {corpus_path}...")
        
        # Clear existing elements in database and graph
        try:
            self.chroma_client.delete_collection(name=self.collection_name)
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name, 
                metadata={"hnsw:space": "cosine"}
            )
        except Exception:
            pass

        self.graph = nx.Graph()

        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus path {corpus_path} does not exist.")

        documents_processed = 0
        total_chunks = 0

        for filename in os.listdir(corpus_path):
            if filename.endswith(".txt"):
                filepath = os.path.join(corpus_path, filename)
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                # Fair comparison: chunk using exact same parameters
                char_chunk_size = NAIVE_CHUNK_SIZE * 3
                char_overlap = NAIVE_CHUNK_OVERLAP * 3
                chunks = split_text_chunks(content, char_chunk_size, char_overlap)

                if not chunks:
                    continue

                # Batch generate embeddings for the chunks
                embeddings = self.embedding.get_embeddings(chunks)
                
                # Add batch to Chroma DB
                metadatas = []
                ids = []
                for i, chunk in enumerate(chunks):
                    metadatas.append({
                        "source": filename,
                        "chunk_index": i
                    })
                    ids.append(f"{filename}_chunk_{i}")

                self.collection.add(
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                    ids=ids
                )

                # Populate NetworkX Graph
                for i, chunk in enumerate(chunks):
                    chunk_node_id = f"chunk_{filename}_{i}"
                    # 1. Add Chunk Node
                    self.graph.add_node(
                        chunk_node_id,
                        type="chunk",
                        text=chunk,
                        source=filename
                    )

                    # Extract Entities
                    entities = self.entity_extractor.extract(chunk)

                    # 2. Add Entity Nodes and Edges
                    for ent in entities:
                        ent_node_id = f"entity_{ent}"
                        self.graph.add_node(
                            ent_node_id,
                            type="entity",
                            name=ent
                        )
                        # Add Chunk-Entity edge
                        self.graph.add_edge(chunk_node_id, ent_node_id, type="chunk_entity")

                    # 3. Add Entity-Entity edges (co-occurrence)
                    for j in range(len(entities)):
                        for k in range(j + 1, len(entities)):
                            ent_a = f"entity_{entities[j]}"
                            ent_b = f"entity_{entities[k]}"
                            
                            if self.graph.has_edge(ent_a, ent_b):
                                self.graph[ent_a][ent_b]["weight"] += 1
                            else:
                                self.graph.add_edge(ent_a, ent_b, type="entity_entity", weight=1)

                documents_processed += 1
                total_chunks += len(chunks)
                print(f"Indexed {filename}: split into {len(chunks)} chunks and extracted graph entities.")

        # Persist graph JSON representation
        self._save_graph()
        print(f"GraphRAG Index built successfully. Processed {documents_processed} files, indexed {total_chunks} chunks.")

    # =========================
    # RETRIEVAL
    # =========================
    def retrieve(self, question: str, k: int = NAIVE_TOP_K):
        # Edge case: check collection size
        count = self.collection.count()
        if count == 0 or self.graph.number_of_nodes() == 0:
            return []

        # Step 1: Vector Search (Retrieve top k * 3 chunks)
        q_emb = self.embedding.get_embedding(question)
        candidate_multiplier = 3
        n_results = min(k * candidate_multiplier, count)
        
        results = self.collection.query(
            query_embeddings=[q_emb],
            n_results=n_results
        )

        # Parse Vector Results
        candidates = []
        if results and results.get("documents") and len(results["documents"]) > 0:
            documents = results["documents"][0]
            metadatas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(documents)
            distances = results["distances"][0] if results.get("distances") else [0.0] * len(documents)

            for i in range(len(documents)):
                doc = documents[i]
                meta = metadatas[i]
                vector_sim = 1.0 - distances[i]  # Cosine similarity translation
                
                candidates.append({
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "chunk_index": meta.get("chunk_index", 0),
                    "vector_sim": vector_sim
                })

        # Step 2: Entity Extraction
        # a) Extract from question
        query_entities = self.entity_extractor.extract(question)
        
        # b) Extract from retrieved candidate chunks (using Graph lookups)
        retrieved_entities = []
        for cand in candidates:
            chunk_node_id = f"chunk_{cand['source']}_{cand['chunk_index']}"
            if self.graph.has_node(chunk_node_id):
                for neighbor in self.graph.neighbors(chunk_node_id):
                    if self.graph.nodes[neighbor].get("type") == "entity":
                        retrieved_entities.append(self.graph.nodes[neighbor].get("name"))
        
        # Deduplicate
        retrieved_entities = list(dict.fromkeys(retrieved_entities))

        # Step 3: Graph Expansion (multi-hop up to depth 2)
        start_nodes = []
        for ent in set(query_entities + retrieved_entities):
            node_id = f"entity_{ent}"
            if self.graph.has_node(node_id):
                start_nodes.append(node_id)

        # Prioritized subgraph assembly (staying within the 100-node hard limit)
        subgraph_nodes = []
        
        # Priority 1: Start Nodes
        for node in start_nodes:
            if len(subgraph_nodes) >= 100:
                break
            if node not in subgraph_nodes:
                subgraph_nodes.append(node)

        # Priority 2: Depth 1 Neighbors
        depth_1_neighbors = []
        for node in start_nodes:
            for neighbor in self.graph.neighbors(node):
                if neighbor not in start_nodes:
                    depth_1_neighbors.append(neighbor)
        
        depth_1_neighbors = list(dict.fromkeys(depth_1_neighbors))
        for node in depth_1_neighbors:
            if len(subgraph_nodes) >= 100:
                break
            if node not in subgraph_nodes:
                subgraph_nodes.append(node)

        # Priority 3: Depth 2 Neighbors
        if len(subgraph_nodes) < 100:
            depth_2_neighbors = []
            for node in depth_1_neighbors:
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in start_nodes and neighbor not in depth_1_neighbors:
                        depth_2_neighbors.append(neighbor)
            
            depth_2_neighbors = list(dict.fromkeys(depth_2_neighbors))
            for node in depth_2_neighbors:
                if len(subgraph_nodes) >= 100:
                    break
                if node not in subgraph_nodes:
                    subgraph_nodes.append(node)

        # Extract induced subgraph & Compute Degree Centrality
        subgraph = self.graph.subgraph(subgraph_nodes)
        
        # Step 4: Centrality Computation
        if subgraph.number_of_nodes() > 1:
            degree_centrality = nx.degree_centrality(subgraph)
        else:
            degree_centrality = {n: 0.0 for n in subgraph.nodes}

        # Step 5: Chunk Scoring
        scored_candidates = []
        for cand in candidates:
            chunk_node_id = f"chunk_{cand['source']}_{cand['chunk_index']}"
            
            # Extract entities in this chunk from the graph
            chunk_entities = []
            if self.graph.has_node(chunk_node_id):
                for neighbor in self.graph.neighbors(chunk_node_id):
                    if self.graph.nodes[neighbor].get("type") == "entity":
                        chunk_entities.append(self.graph.nodes[neighbor].get("name"))

            # Calculate entity overlap score
            if query_entities:
                overlap = len(set(query_entities) & set(chunk_entities))
                overlap_score = overlap / len(query_entities)
            else:
                overlap_score = 0.0

            # Calculate average centrality score
            centrality_scores = []
            for ent in chunk_entities:
                ent_node_id = f"entity_{ent}"
                if ent_node_id in degree_centrality:
                    centrality_scores.append(degree_centrality[ent_node_id])
            
            avg_centrality = sum(centrality_scores) / len(centrality_scores) if centrality_scores else 0.0

            # S(Ci) = 0.5 * vector_sim + 0.3 * entity_overlap + 0.2 * average_centrality
            final_score = (
                0.5 * cand["vector_sim"] +
                0.3 * overlap_score +
                0.2 * avg_centrality
            )

            scored_candidates.append({
                "text": cand["text"],
                "source": cand["source"],
                "score": final_score
            })

        # Step 6: Final Selection (Sort by score and return top k)
        ranked = sorted(
            scored_candidates,
            key=lambda x: x["score"],
            reverse=True
        )
        return ranked[:k]

    # =========================
    # GENERATION
    # =========================
    def _generate(self, question, contexts):
        context_texts = []
        for c in contexts:
            source = c.get("source", "unknown")
            doc_text = c.get("text", "")
            context_texts.append(f"Context from {source}:\n{doc_text}\n---")
        context_str = "\n".join(context_texts)

        # Same prompt and generation settings as Naive/Light RAG for fairness
        system_prompt = (
            "You are a helpful AI assistant. Answer the user query strictly using the provided context. "
            "If the context does not contain the answer, say that you cannot find the answer in the provided documents. "
            "Be concise and factually correct."
        )
        user_prompt = f"Context:\n{context_str}\n\nUser Query: {question}"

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

        # Save query log to graph_rag_retrieval.jsonl
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_entry) + "\n")

        # Conforms to BaseRAGSystem schema
        return {
            "question_id": question_id,
            "question": question,
            "generated_answer": answer,
            "retrieved_contexts": retrieved_contexts,
            "latency_seconds": latency
        }
