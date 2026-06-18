from abc import ABC, abstractmethod

class BaseRAGSystem(ABC):
    """
    Abstract base class for all RAG system paradigms.
    Guarantees standard APIs for indexing and query execution.
    """

    @abstractmethod
    def build_index(self, corpus_path: str):
        """
        Ingests documents from corpus_path, builds the database or graph index,
        and persists the index locally.
        """
        pass

    @abstractmethod
    def retrieve_and_generate(self, question: str, question_id: int = None) -> dict:
        """
        Executes similarity search/retrieval, constructs prompt context,
        generates answer from generation LLM, and records logs.
        
        Returns:
            dict: {
                "generated_answer": str,
                "retrieved_contexts": list of dicts [{"source": str, "text": str}],
                "latency_seconds": float
            }
        """
        pass
