import os
import argparse
import json
import pandas as pd
from src.config import CORPUS_DIR, DATASET_PATH, RESULTS_DIR, LOGS_DIR, LLM_GENERATION_MODEL, LLM_JUDGE_MODEL
from src.utils.validator import DatasetValidator
from src.utils.ollama_client import OllamaClient
from src.core.naive_rag import NaiveRAGSystem
from src.core.light_rag import LightRAGSystem
from src.core.graph_rag import GraphRAGSystem
from src.evaluator.metrics import MetricsEngine
from src.evaluator.judge import LLMJudge

def run_validation():
    print("\n=== STAGE 0: DATASET GROUNDING VALIDATION ===")
    validator = DatasetValidator(corpus_dir=CORPUS_DIR, dataset_path=DATASET_PATH)
    validator.validate()

def run_indexing(system="naive"):
    print(f"\n=== STAGE 1: INDEX CONSTRUCTION ({system.upper()} RAG) ===")
    # Check Ollama service availability
    client = OllamaClient()
    if not client.is_healthy(LLM_GENERATION_MODEL):
        print(f"Error: Ollama service is not running or model '{LLM_GENERATION_MODEL}' is not pulled.")
        print("Please check your local Ollama installation via 'ollama list' and ensure the model is pulled.")
        return

    if system == "naive":
        rag_system = NaiveRAGSystem()
    elif system == "light":
        rag_system = LightRAGSystem()
    elif system == "graph":
        rag_system = GraphRAGSystem()
    else:
        print(f"Error: Unknown system '{system}'")
        return

    rag_system.build_index(corpus_path=CORPUS_DIR)

def run_queries(system="naive"):
    print(f"\n=== STAGE 2: QUERY EXECUTION ({system.upper()} RAG) ===")
    # Check Ollama health
    client = OllamaClient()
    if not client.is_healthy(LLM_GENERATION_MODEL):
        print(f"Error: Ollama service is not running or model '{LLM_GENERATION_MODEL}' is not pulled.")
        return

    # Load dataset questions
    if not os.path.exists(DATASET_PATH):
        print(f"Error: Dataset not found at {DATASET_PATH}. Please run validation stage first.")
        return

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        questions = json.load(f)

    if system == "naive":
        rag_system = NaiveRAGSystem()
    elif system == "light":
        rag_system = LightRAGSystem()
    elif system == "graph":
        rag_system = GraphRAGSystem()
    else:
        print(f"Error: Unknown system '{system}'")
        return

    results = []

    # Clear previous query log
    if os.path.exists(rag_system.log_file):
        os.remove(rag_system.log_file)

    print(f"Running {system.upper()} RAG on {len(questions)} questions...")
    for idx, q in enumerate(questions):
        q_id = q.get("id")
        question_text = q.get("question")
        
        print(f"[{idx+1}/{len(questions)}] Querying Q{q_id}: {question_text[:50]}...")
        out = rag_system.retrieve_and_generate(question_text, question_id=q_id)
        
        results.append({
            "id": q_id,
            "question": question_text,
            "ground_truth": q.get("answer"),
            "type": q.get("type"),
            "difficulty": q.get("difficulty"),
            "generated_answer": out["generated_answer"],
            "retrieved_contexts": out["retrieved_contexts"],
            "latency_seconds": out["latency_seconds"]
        })

    # Save outputs (system-specific names to keep them coexisting)
    out_path = os.path.join(RESULTS_DIR, f"{system}_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Query execution complete. Results saved to {out_path}")

def run_evaluation(system="naive"):
    print(f"\n=== STAGE 3: METRIC SCORING & LLM JUDGING ({system.upper()} RAG) ===")
    # Check Ollama health for the Judge Model
    client = OllamaClient()
    if not client.is_healthy(LLM_JUDGE_MODEL):
        print(f"Error: Ollama service is not running or model '{LLM_JUDGE_MODEL}' is not pulled.")
        return

    results_path = os.path.join(RESULTS_DIR, f"{system}_results.json")
    if not os.path.exists(results_path):
        print(f"Error: Query results file not found at {results_path}. Please run stage query first with --system {system}.")
        return

    with open(results_path, "r", encoding="utf-8") as f:
        query_results = json.load(f)

    metrics_engine = MetricsEngine()
    judge = LLMJudge(model=LLM_JUDGE_MODEL)
    
    evaluated_records = []
    
    # Summary statistical buckets
    overall_correctness = []
    overall_completeness = []
    overall_similarity = []
    overall_rouge = []
    overall_latency = []
    
    # Fallback retrieval metrics
    overall_entity_coverage = []
    overall_context_coverage = []
    
    print(f"Scoring {len(query_results)} responses...")
    for idx, record in enumerate(query_results):
        q_id = record.get("id")
        question = record.get("question")
        gt = record.get("ground_truth")
        gen = record.get("generated_answer")
        contexts = record.get("retrieved_contexts")
        latency = record.get("latency_seconds")
        
        print(f"[{idx+1}/{len(query_results)}] Scoring Q{q_id}...")
        
        # 1. Primary Semantic Similarity (using BGE-M3 embeddings)
        sem_sim = metrics_engine.compute_semantic_similarity(gen, gt)
        
        # 2. Secondary Lexical (ROUGE-L)
        rouge_l = metrics_engine.compute_rouge_l(gen, gt)
        
        # 3. Primary LLM Judge Scores (Correctness 1-5, Completeness 0-100)
        judge_scores = judge.evaluate_answer(question, gt, gen)
        correctness = judge_scores["correctness"]
        completeness = judge_scores["completeness"]
        
        # 4. Retrieval Metrics (with graceful degradation fallback)
        ret_metrics = metrics_engine.compute_retrieval_metrics(contexts, record)
        
        # Save record metrics
        record_eval = {
            **record,
            "metrics": {
                "correctness_score": correctness,
                "completeness_percentage": completeness,
                "semantic_similarity": sem_sim,
                "rouge_l": rouge_l,
                "retrieved_context_count": ret_metrics.get("retrieved_context_count", 0),
                "fallback_retrieved": ret_metrics.get("fallback_used", True)
            }
        }
        
        if ret_metrics.get("fallback_used"):
            record_eval["metrics"]["entity_coverage"] = ret_metrics.get("entity_coverage", 0.0)
            record_eval["metrics"]["context_coverage"] = ret_metrics.get("context_coverage", 0.0)
            overall_entity_coverage.append(ret_metrics.get("entity_coverage", 0.0))
            overall_context_coverage.append(ret_metrics.get("context_coverage", 0.0))
        else:
            record_eval["metrics"]["hit_rate"] = ret_metrics.get("hit_rate", 0)
            record_eval["metrics"]["mrr"] = ret_metrics.get("mrr", 0.0)
            
        evaluated_records.append(record_eval)
        
        # Append lists for overall stats
        overall_correctness.append(correctness)
        overall_completeness.append(completeness)
        overall_similarity.append(sem_sim)
        overall_rouge.append(rouge_l)
        overall_latency.append(latency)

    # Compute averages
    summary_stats = {
        "avg_correctness": sum(overall_correctness) / len(overall_correctness) if overall_correctness else 0.0,
        "avg_completeness": sum(overall_completeness) / len(overall_completeness) if overall_completeness else 0.0,
        "avg_semantic_similarity": sum(overall_similarity) / len(overall_similarity) if overall_similarity else 0.0,
        "avg_rouge_l": sum(overall_rouge) / len(overall_rouge) if overall_rouge else 0.0,
        "avg_latency_seconds": sum(overall_latency) / len(overall_latency) if overall_latency else 0.0
    }
    
    if overall_entity_coverage:
        summary_stats["avg_entity_coverage"] = sum(overall_entity_coverage) / len(overall_entity_coverage)
    if overall_context_coverage:
        summary_stats["avg_context_coverage"] = sum(overall_context_coverage) / len(overall_context_coverage)

    # Compile the final evaluation structure
    system_names = {
        "naive": "Naive RAG",
        "light": "LightRAG",
        "graph": "GraphRAG"
    }
    final_output = {
        "system": system_names.get(system, f"{system.upper()} RAG"),
        "summary": summary_stats,
        "records": evaluated_records
    }

    eval_out_path = os.path.join(RESULTS_DIR, f"{system}_final_evaluation.json")
    with open(eval_out_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)
        
    # Also write to final_evaluation.json for fallback compatibility
    compat_path = os.path.join(RESULTS_DIR, "final_evaluation.json")
    with open(compat_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"Evaluation complete. Final metrics saved to {eval_out_path} and {compat_path}")

def run_summary(system="naive"):
    print(f"\n=== STAGE 4: REPORT SUMMARY ({system.upper()} RAG) ===")
    eval_path = os.path.join(RESULTS_DIR, f"{system}_final_evaluation.json")
    if not os.path.exists(eval_path):
        print(f"Error: Evaluation file not found at {eval_path}. Run evaluate stage first with --system {system}.")
        return

    with open(eval_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary = data.get("summary", {})
    records = data.get("records", [])

    print("\n" + "="*50)
    print(f" BENCHMARK REPORT SUMMARY - {data.get('system', system.upper() + ' RAG')}")
    print("="*50)
    print(f"Total Questions Evaluated : {len(records)}")
    print(f"Avg Correctness (1-5)      : {summary.get('avg_correctness'):.2f}")
    print(f"Avg Completeness (0-100)   : {summary.get('avg_completeness'):.2f}%")
    print(f"Avg Semantic Similarity    : {summary.get('avg_semantic_similarity'):.4f}")
    print(f"Avg ROUGE-L (Secondary)    : {summary.get('avg_rouge_l'):.4f}")
    print(f"Avg Latency (seconds)      : {summary.get('avg_latency_seconds'):.2f}s")
    
    if "avg_entity_coverage" in summary:
        print(f"Avg Entity Coverage (Ret.) : {summary.get('avg_entity_coverage')*100:.2f}%")
    if "avg_context_coverage" in summary:
        print(f"Avg Context Coverage (Ret.): {summary.get('avg_context_coverage'):.4f}")
    print("="*50)

    # Convert records to DataFrame for segment breakdowns
    df = pd.json_normalize(records)
    
    # 1. Performance by Question Type
    print("\n--- Performance Breakdown by Question Type ---")
    type_group = df.groupby("type").agg(
        Count=("id", "count"),
        Avg_Correctness=("metrics.correctness_score", "mean"),
        Avg_Completeness=("metrics.completeness_percentage", "mean"),
        Avg_Semantic_Similarity=("metrics.semantic_similarity", "mean")
    )
    print(type_group.to_markdown())

    # 2. Performance by Difficulty
    print("\n--- Performance Breakdown by Difficulty ---")
    diff_group = df.groupby("difficulty").agg(
        Count=("id", "count"),
        Avg_Correctness=("metrics.correctness_score", "mean"),
        Avg_Completeness=("metrics.completeness_percentage", "mean"),
        Avg_Semantic_Similarity=("metrics.semantic_similarity", "mean")
    )
    print(diff_group.to_markdown())
    print("\n" + "="*50 + "\n")

def main():
    parser = argparse.ArgumentParser(description="RAG Evaluation Pipeline Orchestration")
    parser.add_argument(
        "--stage", 
        choices=["validate", "index", "query", "evaluate", "summary"],
        required=True,
        help="Pipeline stage to execute."
    )
    parser.add_argument(
        "--system",
        choices=["naive", "light", "graph"],
        default="naive",
        help="RAG system to evaluate (naive, light, or graph)."
    )
    args = parser.parse_args()

    if args.stage == "validate":
        run_validation()
    elif args.stage == "index":
        run_indexing(system=args.system)
    elif args.stage == "query":
        run_queries(system=args.system)
    elif args.stage == "evaluate":
        run_evaluation(system=args.system)
    elif args.stage == "summary":
        run_summary(system=args.system)

if __name__ == "__main__":
    main()
