import os
import json
import re
from src.config import CORPUS_DIR, DATASET_PATH, RESULTS_DIR

def clean_text(text: str) -> str:
    """Helper to clean text for normalization."""
    return re.sub(r'\s+', ' ', text.strip().lower())

def check_word_overlap(subset: str, target: str) -> float:
    """
    Calculates the proportion of words in subset that exist in target.
    Excludes punctuation and short common words.
    """
    subset_words = set(re.findall(r'\b\w{3,}\b', subset.lower()))
    target_words = set(re.findall(r'\b\w{3,}\b', target.lower()))
    
    if not subset_words:
        return 0.0
    
    matched = subset_words.intersection(target_words)
    return len(matched) / len(subset_words)

class DatasetValidator:
    def __init__(self, corpus_dir=CORPUS_DIR, dataset_path=DATASET_PATH):
        self.corpus_dir = corpus_dir
        self.dataset_path = dataset_path
        self.corpus_contents = []
        self._load_corpus()

    def _load_corpus(self):
        """Loads all txt files in the corpus directory into memory."""
        if not os.path.exists(self.corpus_dir):
            print(f"Warning: Corpus directory {self.corpus_dir} does not exist.")
            return

        for filename in os.listdir(self.corpus_dir):
            if filename.endswith(".txt"):
                filepath = os.path.join(self.corpus_dir, filename)
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                    self.corpus_contents.append({
                        "filename": filename,
                        "raw_content": content,
                        "normalized": clean_text(content)
                    })
        print(f"Loaded {len(self.corpus_contents)} documents for dataset validation.")

    def validate(self) -> dict:
        """
        Validates dataset.json against the loaded corpus.
        Returns a dictionary representing the validation report.
        """
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset file not found at {self.dataset_path}")

        with open(self.dataset_path, "r", encoding="utf-8") as f:
            questions = json.load(f)

        report = {
            "summary": {
                "total_questions": len(questions),
                "supported": 0,
                "partially_supported": 0,
                "unsupported": 0
            },
            "questions": []
        }

        for q in questions:
            q_id = q.get("id")
            question_text = q.get("question", "")
            answer_text = q.get("answer", "")
            entities = q.get("entities", [])
            
            # 1. Entity existence check
            matched_entities = []
            unmatched_entities = []
            for ent in entities:
                ent_norm = ent.lower().strip()
                if not ent_norm:
                    continue
                found_in_corpus = False
                for doc in self.corpus_contents:
                    if ent_norm in doc["normalized"]:
                        found_in_corpus = True
                        break
                if found_in_corpus:
                    matched_entities.append(ent)
                else:
                    unmatched_entities.append(ent)
            
            # 2. Answer existence check (exact substring check first, then fuzzy)
            answer_norm = clean_text(answer_text)
            answer_found = False
            match_type = "none"
            matching_docs = []

            # Check exact case-insensitive substring
            for doc in self.corpus_contents:
                if answer_norm in doc["normalized"]:
                    answer_found = True
                    match_type = "exact"
                    matching_docs.append(doc["filename"])
            
            # If not exact substring, do a word-overlap fuzzy check (e.g. >= 75% words match in a doc)
            if not answer_found:
                for doc in self.corpus_contents:
                    overlap_ratio = check_word_overlap(answer_text, doc["raw_content"])
                    if overlap_ratio >= 0.75:
                        answer_found = True
                        match_type = "fuzzy"
                        matching_docs.append(doc["filename"])
                        
            # Determine overall support status
            all_entities_matched = len(unmatched_entities) == 0 and len(matched_entities) > 0
            any_entities_matched = len(matched_entities) > 0
            
            if answer_found and all_entities_matched:
                status = "supported"
            elif answer_found or any_entities_matched:
                status = "partially_supported"
            else:
                status = "unsupported"

            # Increment count
            report["summary"][status] += 1
            
            report["questions"].append({
                "id": q_id,
                "question": question_text,
                "status": status,
                "matched_entities": matched_entities,
                "unmatched_entities": unmatched_entities,
                "answer_matched": answer_found,
                "answer_match_type": match_type,
                "source_documents": matching_docs
            })

        # Save the report
        os.makedirs(RESULTS_DIR, exist_ok=True)
        report_path = os.path.join(RESULTS_DIR, "validation_report.json")
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            
        print(f"Validation report saved to {report_path}")
        print(f"Validation Summary: {report['summary']}")
        return report

if __name__ == "__main__":
    validator = DatasetValidator()
    validator.validate()
