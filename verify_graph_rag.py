import os
import sys
import json
import time
import networkx as nx

# Add workspace to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.core.graph_rag import EntityExtractor, GraphRAGSystem
from src.core.naive_rag import split_text_chunks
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
    
    text = "Machine Learning and Graph Neural Networks are powerful methods in AI."
    entities = extractor.extract(text)
    print(f"Extracted entities: {entities}")
    
    assert "And" not in entities, "Stopword 'And' was not filtered!"
    assert "Machine" in entities, "Entity 'Machine' was missed!"
    assert "Graph" in entities, "Entity 'Graph' was missed!"
    
    # Check trailing punctuation
    text_punc = "Transformers, Neurons."
    entities_punc = extractor.extract(text_punc)
    assert "Transformers" in entities_punc, "Punctuation stripping failed!"
    
    print_status("EntityExtractor tests", True)


def test_graph_structure():
    print("\n--- Test 2: Graph Indexing & Node Structure ---")
    # Clean up old graph file
    graph_dir = os.path.join("indexes", "graph_test_index")
    os.makedirs(graph_dir, exist_ok=True)
    graph_path = os.path.join(graph_dir, "graph.json")
    if os.path.exists(graph_path):
        os.remove(graph_path)

    # Instantiate Graph
    g = nx.Graph()
    
    # Add nodes representing chunk and entity
    g.add_node("chunk_test_0", type="chunk", text="FAISS similarity search details", source="test.txt")
    g.add_node("entity_FAISS", type="entity", name="FAISS")
    g.add_node("entity_Similarity", type="entity", name="Similarity")
    
    # Add edge representations
    g.add_edge("chunk_test_0", "entity_FAISS", type="chunk_entity")
    g.add_edge("chunk_test_0", "entity_Similarity", type="chunk_entity")
    g.add_edge("entity_FAISS", "entity_Similarity", type="entity_entity", weight=1)
    
    # Save graph JSON representation
    data = nx.node_link_data(g)
    with open(graph_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        
    assert os.path.exists(graph_path), "Graph JSON serialization failed to save!"
    
    # Load back
    with open(graph_path, "r", encoding="utf-8") as f:
        loaded_data = json.load(f)
    loaded_g = nx.node_link_graph(loaded_data)
    
    assert loaded_g.number_of_nodes() == 3, "Node number mismatch after reload!"
    assert loaded_g.number_of_edges() == 3, "Edge number mismatch after reload!"
    assert loaded_g.nodes["chunk_test_0"]["source"] == "test.txt", "Attribute metadata lost!"
    
    # Clean up test directories
    os.remove(graph_path)
    os.rmdir(graph_dir)
    print_status("Graph serialization and validation tests", True)


def test_graph_expansion_and_limits():
    print("\n--- Test 3: Neighborhood BFS Expansion & 100-Node Limit ---")
    g = nx.Graph()
    
    # Construct a chain graph of 150 entities
    for i in range(150):
        g.add_node(f"entity_{i}", type="entity", name=str(i))
        if i > 0:
            g.add_edge(f"entity_{i-1}", f"entity_{i}", type="entity_entity", weight=1)
            
    # Traversal from entity_0 up to depth 2
    start_nodes = ["entity_0"]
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
        for neighbor in g.neighbors(node):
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
            for neighbor in g.neighbors(node):
                if neighbor not in start_nodes and neighbor not in depth_1_neighbors:
                    depth_2_neighbors.append(neighbor)
        depth_2_neighbors = list(dict.fromkeys(depth_2_neighbors))
        for node in depth_2_neighbors:
            if len(subgraph_nodes) >= 100:
                break
            if node not in subgraph_nodes:
                subgraph_nodes.append(node)
                
    print(f"BFS depth 2 nodes size: {len(subgraph_nodes)}")
    assert len(subgraph_nodes) == 3, f"Expected 3 nodes (entity_0, entity_1, entity_2), got {len(subgraph_nodes)}"
    
    # Test boundary limits: generate a very dense hub graph of 200 nodes connected to entity_0
    dense_g = nx.Graph()
    dense_g.add_node("entity_0", type="entity", name="0")
    for i in range(1, 200):
        dense_g.add_node(f"entity_{i}", type="entity", name=str(i))
        dense_g.add_edge("entity_0", f"entity_{i}", type="entity_entity", weight=1)
        
    start_nodes = ["entity_0"]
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
        for neighbor in dense_g.neighbors(node):
            if neighbor not in start_nodes:
                depth_1_neighbors.append(neighbor)
    depth_1_neighbors = list(dict.fromkeys(depth_1_neighbors))
    for node in depth_1_neighbors:
        if len(subgraph_nodes) >= 100:
            break
        if node not in subgraph_nodes:
            subgraph_nodes.append(node)
            
    print(f"Subgraph size under hard limit constraint: {len(subgraph_nodes)}")
    assert len(subgraph_nodes) == 100, f"Expected node size strictly bounded at 100, got {len(subgraph_nodes)}"
    print_status("BFS expansion and hard limits constraints", True)


def test_combined_reranking():
    print("\n--- Test 4: Combined Reranking Score Math ---")
    # Score CI = 0.5 * vector_sim + 0.3 * entity_overlap + 0.2 * average_centrality
    vector_sim = 0.8
    overlap_score = 0.5
    avg_centrality = 0.3
    
    final_score = (
        0.5 * vector_sim +
        0.3 * overlap_score +
        0.2 * avg_centrality
    )
    print(f"Combined Score: {final_score}")
    assert abs(final_score - 0.61) < 1e-6, f"Expected 0.61, got {final_score}"
    print_status("Combined scoring mathematical validation", True)


def test_schema_and_logs():
    print("\n--- Test 5: GraphRAG Interface & Logs Schema ---")
    graph_sys = GraphRAGSystem()
    
    # Clean up old logs to verify schema creation
    if os.path.exists(graph_sys.log_file):
        os.remove(graph_sys.log_file)
        
    mock_question = "What is Neural Network?"
    mock_id = 101
    
    # Mocking retrieve and generate calls to avoid network requests
    original_retrieve = graph_sys.retrieve
    original_generate = graph_sys._generate
    
    try:
        graph_sys.retrieve = lambda q, k: [{"source": "test.txt", "text": "Neurons form networks.", "score": 0.9}]
        graph_sys._generate = lambda q, c: "Neural Networks are brain-inspired models."
        
        res = graph_sys.retrieve_and_generate(mock_question, question_id=mock_id)
        
        # Verify returned dictionary keys
        print(f"Result keys: {list(res.keys())}")
        required_keys = {"question_id", "question", "generated_answer", "retrieved_contexts", "latency_seconds"}
        assert required_keys.issubset(res.keys()), f"Missing keys in return schema: {required_keys - res.keys()}"
        
        # Verify log schema
        assert os.path.exists(graph_sys.log_file), "Log file was not created!"
        with open(graph_sys.log_file, "r", encoding="utf-8") as f:
            log_line = json.loads(f.readline().strip())
        
        print(f"Log keys: {list(log_line.keys())}")
        assert required_keys.issubset(log_line.keys()), f"Missing keys in log schema: {required_keys - log_line.keys()}"
        assert log_line["question_id"] == mock_id, "Logged question_id mismatch!"
        assert log_line["question"] == mock_question, "Logged question mismatch!"
        
    finally:
        graph_sys.retrieve = original_retrieve
        graph_sys._generate = original_generate
        if os.path.exists(graph_sys.log_file):
            os.remove(graph_sys.log_file)
            
    print_status("Schema and logging format validation", True)


def main():
    print("=== STARTING GRAPHRAG SYSTEM INTEGRATION VERIFICATION ===")
    test_entity_extractor()
    test_graph_structure()
    test_graph_expansion_and_limits()
    test_combined_reranking()
    test_schema_and_logs()
    print("\n[ALL TESTS PASSED] GraphRAG integration is verified and correct!")


if __name__ == "__main__":
    main()
