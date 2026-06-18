import numpy as np
from rouge_score import rouge_scorer
from src.utils.embedding_helper import EmbeddingHelper

def get_cosine_similarity(v1, v2) -> float:
    """Computes the cosine similarity between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))

class MetricsEngine:
    def __init__(self):
        self.embedding_helper = EmbeddingHelper()
        self.rouge_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    def compute_rouge_l(self, generated_answer: str, ground_truth_answer: str) -> float:
        """Calculates ROUGE-L recall score."""
        if not generated_answer or not ground_truth_answer:
            return 0.0
        scores = self.rouge_scorer.score(ground_truth_answer, generated_answer)
        return float(scores["rougeL"].recall)

    def compute_semantic_similarity(self, generated_answer: str, ground_truth_answer: str) -> float:
        """Calculates semantic similarity based on local BGE-M3 embeddings."""
        if not generated_answer or not ground_truth_answer:
            return 0.0
        v1 = self.embedding_helper.get_embedding(generated_answer)
        v2 = self.embedding_helper.get_embedding(ground_truth_answer)
        return get_cosine_similarity(v1, v2)

    def compute_retrieval_metrics(self, retrieved_contexts: list, question_obj: dict) -> dict:
        """
        Computes retrieval metrics. If ground-truth source documents are available,
        computes Hit Rate and MRR. Otherwise, falls back to Entity Coverage,
        Context Coverage, and Context Count.
        """
        # Concatenate retrieved text for scanning
        retrieved_text_full = " ".join([ctx.get("text", "").lower() for ctx in retrieved_contexts])
        
        # Check if ground truth document labels exist
        # Supporting fields like 'source_documents', 'source_document', or 'ground_truth_docs'
        gt_docs = question_obj.get("source_documents") or question_obj.get("source_document") or question_obj.get("ground_truth_docs")
        if isinstance(gt_docs, str):
            gt_docs = [gt_docs]
            
        has_gt_labels = gt_docs is not None and len(gt_docs) > 0
        
        results = {
            "retrieved_context_count": len(retrieved_contexts),
            "fallback_used": not has_gt_labels
        }
        
        if has_gt_labels:
            # Clean ground truth names
            gt_docs_cleaned = [doc.lower().strip() for doc in gt_docs]
            
            # Hit Rate @ K (was any correct document retrieved?)
            hit = 0
            mrr = 0.0
            
            for idx, ctx in enumerate(retrieved_contexts):
                source = ctx.get("source", "").lower().strip()
                if source in gt_docs_cleaned:
                    hit = 1
                    if mrr == 0.0:
                        mrr = 1.0 / (idx + 1)
            
            results["hit_rate"] = hit
            results["mrr"] = mrr
        else:
            # Fallback metrics:
            # 1. Entity Coverage: Ratio of question entities found in retrieved contexts
            entities = question_obj.get("entities", [])
            if entities:
                matched_count = 0
                for ent in entities:
                    if ent.lower().strip() in retrieved_text_full:
                        matched_count += 1
                results["entity_coverage"] = matched_count / len(entities)
            else:
                results["entity_coverage"] = 1.0  # 100% if no entities specified
                
            # 2. Context Coverage: Semantic similarity between retrieved context and ground-truth answer
            ground_truth_answer = question_obj.get("answer", "")
            if retrieved_text_full and ground_truth_answer:
                try:
                    # Avoid embedding extremely long contexts to prevent out of memory
                    truncated_context = retrieved_text_full[:15000]
                    v_context = self.embedding_helper.get_embedding(truncated_context)
                    v_gt = self.embedding_helper.get_embedding(ground_truth_answer)
                    results["context_coverage"] = get_cosine_similarity(v_context, v_gt)
                except Exception as e:
                    print(f"Error computing Context Coverage: {e}")
                    results["context_coverage"] = 0.0
            else:
                results["context_coverage"] = 0.0

        return results
