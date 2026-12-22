"""Small wrapper around the Groq chat API.

The API key is read from the GROQ_API_KEY environment variable. A local .env
file works too. The key must never be written in the code.
"""

import os

from dotenv import load_dotenv
from groq import Groq, GroqError

load_dotenv()

DEFAULT_MODEL = "openai/gpt-oss-20b"


class LLMError(RuntimeError):
    """Raised with a message that is safe to show to the user."""


def ask(prompt: str, system: str | None = None) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise LLMError("GROQ_API_KEY is not set. See the README for how to add it.")

    messages = [{"role": "user", "content": prompt}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    try:
        completion = Groq(api_key=api_key).chat.completions.create(
            messages=messages, model=os.getenv("GROQ_MODEL") or DEFAULT_MODEL
        )
    except GroqError as error:
        raise LLMError(f"The Groq request failed ({type(error).__name__}).") from error
    return completion.choices[0].message.content or ""
