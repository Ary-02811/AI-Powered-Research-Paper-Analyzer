
import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = "gemini-3.5-flash-lite"


def get_gemini_model():
    """
    Initialize and return the Gemini language model.
    """

    if not API_KEY:
        raise ValueError(
            "GEMINI_API_KEY not found. Check your .env file."
        )

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=API_KEY,
        max_output_tokens=2048
    )


def generate_response(prompt: str) -> str:
    """
    Send a prompt to Gemini and return clean text.
    """

    if not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    model = get_gemini_model()

    response = model.invoke(prompt)

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts = [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
        ]

        return "\n".join(text_parts)

    return str(content)
