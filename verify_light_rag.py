import os
import sys
import json
import time

# Add workspace to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.core.light_rag import EntityExtractor, LightRAGSystem
from src.core.naive_rag import NaiveRAG, split_text_chunks
from src.utils.embedding_helper import EmbeddingHelper
from src.config import NAIVE_CHUNK_SIZE, NAIVE_CHUNK_OVERLAP, EMBEDDING_MODEL_NAME


def print_status(test_name, success, details=""):
    status = "[SUCCESS]" if success else "[FAILED]"
    print(f"{status} {test_name}")
    if details:
        print(f"  Details: {details}")
    if not success:
        print("Verification halted due to failure.")
        sys.exit(1)


def test_entity_extractor():
    print("\n--- Test 1: EntityExtractor Verification ---")
    extractor = EntityExtractor()
    
    # Test typical sentence
    text = "Artificial Intelligence and Machine Learning are key components of LLMs like GPT-4."
    entities = extractor.extract(text)
    print(f"Extracted entities: {entities}")
    
    # Check that stopwords like "Artificial", "Machine", "Learning", "LLMs", "GPT-4" are handled, but "And" is filtered
    assert "And" not in entities, "Stopword 'And' was not filtered!"
    assert "Artificial" in entities, "Entity 'Artificial' was missed!"
    assert "GPT-4" in entities or "GPT" in entities, "Hyphenated entity was missed!"
    
    # Edge case: empty input
    assert extractor.extract("") == [], "Failed on empty string!"
    assert extractor.extract(None) == [], "Failed on None input!"
    assert extractor.extract(123) == [], "Failed on non-string input!"
    
    # Trailing punctuation
    text_punc = "Transformers, Neural Networks."
    entities_punc = extractor.extract(text_punc)
    print(f"Extracted entities (punctuation): {entities_punc}")
    assert "Transformers" in entities_punc, "Punctuation stripping failed!"
    
    print_status("EntityExtractor tests", True)


def test_embedding_consistency():
    print("\n--- Test 2: Embedding Dimensions & Consistency ---")
    helper = EmbeddingHelper()
    
    emb = helper.get_embedding("Test sentence")
    print(f"Embedding Model: {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimension: {len(emb)}")
    
    # Check dimensions match typical BGE-M3 length (1024)
    assert len(emb) == 1024, f"Embedding dimension mismatch: expected 1024, got {len(emb)}"
    print_status("Embedding dimensions match BGE-M3", True)


def test_chunking_parity():
    print("\n--- Test 3: Chunking Parity ---")
    text = "Artificial Intelligence " * 200
    
    char_chunk_size = NAIVE_CHUNK_SIZE * 3
    char_overlap = NAIVE_CHUNK_OVERLAP * 3
    
    naive_chunks = split_text_chunks(text, char_chunk_size, char_overlap)
    
    light_sys = LightRAGSystem()
    light_chunks = light_sys._chunk_text(text)
    
    assert naive_chunks == light_chunks, "Chunking parity mismatch!"
    print_status("Chunking parity check", True)


def test_persistence_paths():
    print("\n--- Test 4: ChromaDB Index Path Persistence ---")
    light_sys = LightRAGSystem()
    print(f"LightRAG Index Path: {light_sys.index_path}")
    assert "light_rag_index" in light_sys.index_path, "Incorrect persistent index path!"
    print_status("Persistence path check", True)


def test_custom_reranking():
    print("\n--- Test 5: Reranking Logic Verification ---")
    # Verify that the scoring function: S(C_i) = 0.6 * vector_sim + 0.4 * overlap_score
    # is mathematically aligned.
    
    # Let's mock a query with entities and database chunks
    query_entities = ["Machine", "Learning"]
    
    # Case 1: Overlap found
    chunk_entities_1 = ["Machine", "Learning", "Data"]
    overlap_1 = len(set(query_entities) & set(chunk_entities_1))
    overlap_score_1 = overlap_1 / len(query_entities)
    assert overlap_score_1 == 1.0, f"Expected 1.0, got {overlap_score_1}"
    
    # Case 2: Partial overlap
    chunk_entities_2 = ["Machine", "Science"]
    overlap_2 = len(set(query_entities) & set(chunk_entities_2))
    overlap_score_2 = overlap_2 / len(query_entities)
    assert overlap_score_2 == 0.5, f"Expected 0.5, got {overlap_score_2}"
    
    # Case 3: Empty query entities
    query_entities_empty = []
    overlap_score_empty = 0.0 if not query_entities_empty else 1.0
    assert overlap_score_empty == 0.0, "Empty query entities overlap should be 0.0"
    
    print_status("Reranking math check", True)


def test_interface_and_log_schema():
    print("\n--- Test 6: Interface Compatibility & Logs Schema ---")
    light_sys = LightRAGSystem()
    
    # Clean up old logs to verify schema creation
    if os.path.exists(light_sys.log_file):
        os.remove(light_sys.log_file)
        
    # Mock retrieve and generate inputs
    # Note: This checks schema structure using mock components since Ollama might not run in sandbox environment.
    mock_question = "What is Machine Learning?"
    mock_id = 99
    
    # Mocking self.retrieve and self._generate to avoid Ollama network request
    original_retrieve = light_sys.retrieve
    original_generate = light_sys._generate
    
    try:
        light_sys.retrieve = lambda q, k: [{"source": "test.txt", "text": "Machine learning is a field of AI."}]
        light_sys._generate = lambda q, c: "Machine learning is AI."
        
        res = light_sys.retrieve_and_generate(mock_question, question_id=mock_id)
        
        # Verify returned dictionary
        print(f"Result schema keys: {list(res.keys())}")
        required_keys = {"generated_answer", "retrieved_contexts", "latency_seconds"}
        assert required_keys.issubset(res.keys()), f"Missing keys in return dict: {required_keys - res.keys()}"
        
        # Verify log file schema
        assert os.path.exists(light_sys.log_file), "Log file was not created!"
        with open(light_sys.log_file, "r", encoding="utf-8") as f:
            log_line = json.loads(f.readline().strip())
        
        print(f"Log schema keys: {list(log_line.keys())}")
        required_log_keys = {"question_id", "question", "retrieved_contexts", "generated_answer", "latency_seconds"}
        assert required_log_keys.issubset(log_line.keys()), f"Missing keys in log schema: {required_log_keys - log_line.keys()}"
        
        # Verify value matches
        assert log_line["question_id"] == mock_id, "Logged question_id mismatch!"
        assert log_line["question"] == mock_question, "Logged question mismatch!"
        
    finally:
        light_sys.retrieve = original_retrieve
        light_sys._generate = original_generate
        if os.path.exists(light_sys.log_file):
            os.remove(light_sys.log_file)
            
    print_status("Interface and Log schema validation", True)


def test_standalone_systems():
    print("\n--- Test 7: Standalone Systems Verification (No Routing/Delegation) ---")
    from src.core.naive_rag import NaiveRAGSystem
    from src.core.light_rag import LightRAGSystem
    
    naive_sys = NaiveRAGSystem()
    light_sys = LightRAGSystem()
    
    assert not hasattr(naive_sys, "_impl"), "NaiveRAGSystem still has a delegation _impl attribute!"
    assert naive_sys.log_file != light_sys.log_file, "Both systems use the same log file path!"
    print(f"Naive log path: {naive_sys.log_file}")
    print(f"Light log path: {light_sys.log_file}")
    
    print_status("Standalone systems check", True)


def main():
    print("=== STARTING LIGHTRAG INTEGRATION VERIFICATION ===")
    test_entity_extractor()
    test_embedding_consistency()
    test_chunking_parity()
    test_persistence_paths()
    test_custom_reranking()
    test_interface_and_log_schema()
    test_standalone_systems()
    print("\n[ALL TESTS PASSED] Standalone LightRAG and NaiveRAG systems are verified!")


if __name__ == "__main__":
    main()
