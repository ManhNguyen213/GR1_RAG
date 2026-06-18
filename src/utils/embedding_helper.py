from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL_NAME

class EmbeddingHelper:
    _model_instance = None

    @classmethod
    def get_model(cls) -> SentenceTransformer:
        """
        Lazily loads and returns the BAAI/bge-m3 SentenceTransformer model.
        """
        if cls._model_instance is None:
            print(f"Loading local embedding model: {EMBEDDING_MODEL_NAME}...")
            cls._model_instance = SentenceTransformer(EMBEDDING_MODEL_NAME)
            print("Embedding model loaded successfully.")
        return cls._model_instance

    def __init__(self):
        self.model = self.get_model()

    def get_embedding(self, text: str) -> list:
        """
        Generates a 1D vector embedding for a single string.
        """
        embedding = self.model.encode(text, show_progress_bar=False)
        return embedding.tolist()

    def get_embeddings(self, texts: list) -> list:
        """
        Generates embeddings for a batch of strings.
        """
        embeddings = self.model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()
