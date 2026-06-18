import re
from src.config import LLM_JUDGE_MODEL
from src.utils.ollama_client import OllamaClient

class LLMJudge:
    def __init__(self, model=LLM_JUDGE_MODEL):
        self.model = model
        self.ollama_client = OllamaClient()

    def evaluate_answer(self, question: str, ground_truth: str, generated_answer: str) -> dict:
        """
        Queries the local judge LLM to evaluate the generated answer.
        Returns:
            dict: {"correctness": float, "completeness": float}
        """
        system_prompt = (
            "You are an expert AI grading judge. Compare the Student Answer against the Ground Truth Answer for the given Question.\n"
            "Evaluate two parameters:\n\n"
            "1. Correctness: Rate from 1 to 5.\n"
            "   - 5: Perfectly correct, all facts are accurate and align with the ground truth.\n"
            "   - 4: Mostly correct, minor details missing or slightly off, but no direct contradictions.\n"
            "   - 3: Partially correct, has some correct elements but also has factual errors or omissions.\n"
            "   - 2: Mostly incorrect, contains major errors or contradictions.\n"
            "   - 1: Entirely incorrect or irrelevant.\n\n"
            "2. Completeness: Rate from 0 to 100 representing the percentage of ground-truth information captured in the Student Answer.\n\n"
            "Provide your evaluation exactly in this format, with no other text:\n"
            "Correctness: <number between 1 and 5>\n"
            "Completeness: <number between 0 and 100>"
        )

        user_prompt = (
            f"Question: {question}\n"
            f"Ground Truth Answer: {ground_truth}\n"
            f"Student Answer: {generated_answer}\n\n"
            "Evaluation:"
        )

        response = self.ollama_client.chat(
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0
        )

        # Parse responses using robust regex
        correctness = 1.0
        completeness = 0.0

        try:
            correctness_match = re.search(r'Correctness:\s*(\d+(\.\d+)?)', response, re.IGNORECASE)
            if correctness_match:
                correctness = float(correctness_match.group(1))
                # Clamp value
                correctness = max(1.0, min(5.0, correctness))

            completeness_match = re.search(r'Completeness:\s*(\d+(\.\d+)?)', response, re.IGNORECASE)
            if completeness_match:
                completeness = float(completeness_match.group(1))
                # Clamp value
                completeness = max(0.0, min(100.0, completeness))
        except Exception as e:
            print(f"Error parsing judge response: {e}. Raw response: {response}")

        return {
            "correctness": correctness,
            "completeness": completeness,
            "raw_judge_response": response
        }
