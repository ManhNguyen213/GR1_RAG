# RAG Evaluation Framework: Benchmark Specification

This document defines the complete evaluation framework and benchmark specification for the Graduation Research 1 (GR1) project on Retrieval-Augmented Generation (RAG). The objective is to establish a rigorous, reproducible methodology for evaluating and comparing different RAG architectures.

---

## 1. Research Objective

The primary objective of this research is to evaluate and compare the retrieval and generation capabilities of three distinct Retrieval-Augmented Generation (RAG) paradigms: **Naive RAG**, **LightRAG**, and **GraphRAG**. 

Specifically, this benchmark aims to:
- Assess how structural differences in index construction (unstructured text chunks vs. entity-relation graphs vs. hierarchical community summaries) impact the system's ability to answer questions requiring varying levels of reasoning.
- Evaluate performance across three query classes: **single-hop factual**, **multi-hop reasoning**, and **cross-document synthesis**.
- Analyze the trade-offs between answer quality (correctness, completeness), retrieval quality, and system efficiency (latency, index time, API costs).

---

## 2. Systems to Compare

The benchmark evaluates three major classes of RAG architectures:

### 2.1 Naive RAG (Baseline)
- **Indexing Strategy**: Documents are split into fixed-length text chunks with a defined overlap (e.g., chunk size of 512 tokens, overlap of 10%). Chunks are embedded using a dense retriever model and stored in a vector database (e.g., Chroma or FAISS).
- **Retrieval Strategy**: Vector similarity search (Cosine similarity / Inner Product) is performed using the user query's embedding to retrieve the top-$k$ most similar chunks.
- **Generation**: The retrieved chunks are concatenated and stuffed into the LLM system prompt as context along with the query.

### 2.2 LightRAG
- **Indexing Strategy**: Extracts entities and relationships from the text chunks to build a dual-level graph index. It links low-level entity-relation triples with high-level document and global semantic structures.
- **Retrieval Strategy**: Implements a dual-level retrieval algorithm. It combines specific local entity/neighborhood searches with global keyword/semantic searches to retrieve both specific facts and broad contextual themes.
- **Generation**: Context is dynamically assembled from the retrieved local subgraphs and global summary texts.

### 2.3 GraphRAG
- **Indexing Strategy**: Extracts an entity-relation knowledge graph from the corpus. It runs hierarchical community detection (e.g., Leiden algorithm) to group related entities and pre-generates natural language summaries for each detected community at multiple abstraction levels.
- **Retrieval Strategy**: Supports two distinct search mechanisms:
  - **Local Search**: Focuses on specific entities, querying their direct neighbors, properties, and associated text units.
  - **Global Search**: Queries the pre-generated community summaries across the hierarchy to answer broad, thematic, or cross-document questions.
- **Generation**: Responses are synthesized by aggregating outputs from multi-stage Map-Reduce passes over retrieved community summaries or graph entities.

---

## 3. Evaluation Metrics

To capture the multidimensional performance of each system, the framework uses four categories of evaluation metrics:

### 3.1 Answer Correctness
Measures the semantic alignment and factual accuracy of the generated answer compared to the ground-truth answer.
- **LLM-as-a-Judge Correctness**: An evaluator LLM (e.g., GPT-4) rates the answer on a scale from 1 to 5 based on factual alignment, absence of hallucinations, and semantic agreement.
- **BERTScore**: Computes token-level semantic similarity using contextualized embeddings to evaluate text similarity.
- **ROUGE-L**: Measures the longest common subsequence of overlap between the generated and ground-truth answers.

### 3.2 Answer Completeness (Coverage)
Measures the proportion of critical information from the ground-truth answer that is successfully captured in the generated response.
- **Factual Recall (LLM-based)**: The evaluator LLM decomposes the ground-truth answer into independent factual statements (key assertions) and calculates the percentage of these statements that are present in the generated answer:
  $$\text{Completeness} = \frac{\text{Count of Ground-Truth Assertions Met}}{\text{Total Ground-Truth Assertions}}$$

### 3.3 Retrieval Quality
Evaluates the system's ability to fetch the exact context or entities needed to answer the question.
- **Hit Rate @ K**: Binary metric indicating whether the relevant source document (or key entity) is retrieved within the top-$K$ contexts.
- **Mean Reciprocal Rank (MRR)**: Evaluates the rank order of the first correctly retrieved context:
  $$\text{MRR} = \frac{1}{\text{Rank of first relevant context}}$$
- **Normalized Discounted Cumulative Gain (NDCG)**: Evaluates the quality and ranking order of all retrieved contexts based on relevance labels.

### 3.4 Latency and Resource Efficiency
Measures the computational and financial costs associated with each RAG paradigm.
- **End-to-End Latency**: The total time (in seconds) taken from submitting the query to receiving the final generated text token.
- **Indexing Time**: Time required to process the raw corpus and construct the database/graph index.
- **Token Efficiency / Cost**: Average number of input/output tokens processed per query (correlated directly to API costs).

---

## 4. Dataset Statistics

The evaluation utilizes a curated benchmark dataset of **60 questions** derived from a Wikipedia corpus consisting of **26 documents** focused on artificial intelligence, machine learning, deep learning, and classic algorithms.

### 4.1 Question Type Distribution
The questions are categorized into three logical types representing increasing reasoning complexity:

| Question Type | Description | Count | Percentage |
| :--- | :--- | :---: | :---: |
| **Single-hop** | Direct factual questions that can be answered from a single segment or document. | 18 | 30.0% |
| **Multi-hop** | Questions requiring the system to link at least two logical reasoning steps or entities. | 36 | 60.0% |
| **Cross-doc** | High-level synthesis questions requiring integration of concepts across separate files. | 6 | 10.0% |
| **Total** | | **60** | **100%** |

### 4.2 Difficulty Distribution
The questions are annotated with subjective difficulty levels based on the search space size and logical depth required:

- **Easy**: 18 questions (30.0% of total) – Mostly single-hop factual lookups.
- **Medium**: 17 questions (28.3% of total) – Low-hop reasoning or well-defined entity comparisons.
- **Hard**: 25 questions (41.7% of total) – High-hop reasoning, community aggregation, or cross-document syntheses.

---

## 5. Experimental Procedure

To ensure fair and reproducible results, the execution must adhere to the following pipeline:

```mermaid
graph TD
    A[Corpus Ingestion] --> B[System Indexing]
    B --> C1[Naive RAG Vector Index]
    B --> C2[LightRAG Graph Index]
    B --> C3[GraphRAG Community Index]
    D[Benchmark dataset.json] --> E[Query Runner]
    C1 --> E
    C2 --> E
    C3 --> E
    E --> F[Generate System Answers & Record Latency]
    F --> G[Run LLM-as-a-Judge Evaluator]
    G --> H[Compute Automated Metrics ROUGE, BERTScore]
    H --> I[Compile Final Evaluation Results]
```

### Step 1: Standardization of Embeddings and LLMs
- **Embedding Model**: Set to a single model (e.g., `text-embedding-3-small` or `all-MiniLM-L6-v2`) across all three systems.
- **Generation LLM**: Set to a single model (e.g., `gpt-4o-mini` or `gemini-1.5-flash`) with temperature set to `0.0` to eliminate generation variance.

### Step 2: Indexing Phase
- Run the indexing pipeline for each system on the corpus.
- Record:
  - Total time to complete indexing (minutes).
  - Storage size of index on disk (MB).
  - Total tokens spent during the indexing process (API costs).

### Step 3: Query Execution Phase
- Loop through the 60 questions in `dataset.json`.
- For each question:
  - Submit the question to Naive RAG, LightRAG, and GraphRAG.
  - Record the generated answer.
  - Measure and record query latency (seconds) and context retrieval size (tokens/characters).

### Step 4: Metric Scoring Phase
- Run automated evaluations for correctness and completeness using the designated LLM Judge prompt.
- Calculate BERTScore and ROUGE metrics between the generated answers and ground truth answers.
- Calculate retrieval metrics (Hit Rate, MRR) using metadata indicating which documents contain the ground truth facts.

---

## 6. Result Table Templates

The following table structures should be used to report the final benchmark results:

### Template 1: General Performance Summary

| System | Avg Correctness (1-5) | Avg Completeness (%) | BERTScore | ROUGE-L | Avg Latency (s) | Indexing Time (min) | Index Cost ($) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** | | | | | | | |
| **LightRAG** | | | | | | | |
| **GraphRAG (Local)** | | | | | | | |
| **GraphRAG (Global)**| | | | | | | |

### Template 2: Performance Breakdown by Question Type (Correctness Score)

| System | Single-Hop (18 Qs) | Multi-Hop (36 Qs) | Cross-Doc (6 Qs) | Overall |
| :--- | :---: | :---: | :---: | :---: |
| **Naive RAG** | | | | |
| **LightRAG** | | | | |
| **GraphRAG (Local)** | | | | |
| **GraphRAG (Global)**| | | | |

### Template 3: Performance Breakdown by Difficulty (Correctness Score)

| System | Easy (18 Qs) | Medium (17 Qs) | Hard (25 Qs) | Overall |
| :--- | :---: | :---: | :---: | :---: |
| **Naive RAG** | | | | |
| **LightRAG** | | | | |
| **GraphRAG (Local)** | | | | |
| **GraphRAG (Global)**| | | | |

---

## 7. Analysis Questions for Discussion Section

Upon completing the experiment, the discussion section of the Graduation Research report must analyze and answer the following questions:

1. **Structural Inductive Bias**: How does the conversion of documents into a structured Knowledge Graph (GraphRAG/LightRAG) affect answer completeness for multi-hop questions compared to flat text chunks (Naive RAG)?
2. **Global vs. Local Trade-offs**: In what scenarios does GraphRAG’s Global Search outperform its Local Search, and how does LightRAG’s dual-level search compare to both?
3. **Efficiency vs. Quality**: Is the high computational cost (indexing time, token counts, API cost) of GraphRAG justified by the quality differences in the output? What is the cost-performance efficiency of LightRAG compared to the other two?
4. **Impact of Question Hop-Count**: At what number of logical reasoning steps (hops) does Naive RAG’s performance begin to degrade significantly? 
5. **Robustness to Entity Variation**: How does each system handle questions about peripheral entities that are rarely mentioned in the corpus versus primary entities (e.g., LLaMA, BERT)?
6. **Hallucination Rate**: Does the graph representation significantly reduce the generation of factually incorrect statements (hallucinations) on hard reasoning questions compared to Naive RAG?
