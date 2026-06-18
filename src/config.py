import os

# Project base path (automatically resolves to workspace root)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Input & Asset Directories
CORPUS_DIR = os.path.join(BASE_DIR, "corpus_wikipedia_ai_ml")
BENCHMARK_DIR = os.path.join(BASE_DIR, "benchmark")
DATASET_PATH = os.path.join(BENCHMARK_DIR, "dataset.json")

# Output & Storage Directories
INDEX_DIR = os.path.join(BASE_DIR, "indexes")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# Ensure directories exist
for path in [INDEX_DIR, RESULTS_DIR, LOGS_DIR]:
    os.makedirs(path, exist_ok=True)

# Local Model Configurations
OLLAMA_URL = "http://localhost:11434"

# Models (qwen2.5:3b by default, can be replaced individually)
LLM_GENERATION_MODEL = "qwen2.5:3b"
LLM_JUDGE_MODEL = "qwen2.5:3b"

# Retrieval Configurations
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"  # Loaded locally via sentence-transformers
NAIVE_CHUNK_SIZE = 512
NAIVE_CHUNK_OVERLAP = 50
NAIVE_TOP_K = 5
