import requests
import json
from src.config import OLLAMA_URL

class OllamaClient:
    def __init__(self, base_url=OLLAMA_URL):
        self.base_url = base_url.rstrip('/')
        self.chat_url = f"{self.base_url}/api/chat"
        self.generate_url = f"{self.base_url}/api/generate"

    def chat(self, model: str, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """
        Sends a chat request to the local Ollama instance.
        """
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
        try:
            response = requests.post(self.chat_url, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data.get("message", {}).get("content", "").strip()
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with Ollama chat: {e}")
            return ""

    def generate(self, model: str, prompt: str, system: str = "", temperature: float = 0.0) -> str:
        """
        Sends a raw generation request to the local Ollama instance.
        """
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature
            }
        }
        if system:
            payload["system"] = system
            
        try:
            response = requests.post(self.generate_url, json=payload, timeout=60)
            response.raise_for_status()
            data = response.json()
            return data.get("response", "").strip()
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with Ollama generate: {e}")
            return ""

    def is_healthy(self, model: str) -> bool:
        """
        Checks if the Ollama service is healthy and the requested model is pulled and available.
        """
        try:
            # Check status of service
            status_response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if status_response.status_code != 200:
                return False
            
            # Check if model is pulled
            models = [m.get("name") for m in status_response.json().get("models", [])]
            # Match model name (allowing exact match or matching prefix, e.g., 'qwen2.5:3b')
            found = False
            for m in models:
                if m == model or m.startswith(model + ":") or model.startswith(m + ":"):
                    found = True
                    break
            return found
        except Exception:
            return False
