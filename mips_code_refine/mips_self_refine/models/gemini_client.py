import os
import time
import google.generativeai as genai
from typing import List, Optional

class GeminiClient:
    def __init__(self, model: str = "gemini-2.0-flash", temperature: float = 0.2):
        self.model_name = model
        self.temperature = temperature
        
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found.")
        genai.configure(api_key=api_key)
        
        # CRITICAL: Disable safety filters so it writes code freely
        self.safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=genai.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=8192
            ),
            safety_settings=self.safety_settings
        )

    def generate(self, prompt: str, n: int = 1) -> List[str]:
        responses = []
        for _ in range(n):
            try:
                # Use .text accessor safely
                response = self.model.generate_content(prompt)
                if response.text:
                    responses.append(response.text)
                else:
                    responses.append("") # Empty if blocked
            except Exception as e:
                # If blocked, return empty string instead of crashing
                print(f"   [BLOCK/ERROR]: {e}")
                responses.append("")
        return responses