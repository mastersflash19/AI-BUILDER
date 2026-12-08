"""
llm_client.py

Thin wrapper around the Groq API. Same pattern you used in the research
agent project — keep the LLM call isolated from everything else so it's
easy to swap models or providers later.
"""

import os
from dotenv import load_dotenv
from groq import Groq

# Reads the .env file in your project folder and loads GROQ_API_KEY
# into the environment, so os.environ.get() below can find it.
load_dotenv()

MODEL_NAME = "openai/gpt-oss-120b"  # llama-3.3-70b-versatile was deprecated by Groq (Aug 2026)


class LLMClient:
    def __init__(self, api_key: str | None = None):
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """
        Simple single-turn completion. Temperature is kept low by default
        because RAG answers should be grounded and consistent, not creative.
        """
        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content