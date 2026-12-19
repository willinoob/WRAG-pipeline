import os
from dotenv import load_dotenv
from google import genai

load_dotenv()
class GeminiGenerateur:
    def __init__(self, model_name: str = "gemini-3.5-flash-lite"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model_name = model_name
    def generate(self, prompt: str) -> str:
        response = self.client.models.generate_content(model=self.model_name, contents=prompt)
        return response.text