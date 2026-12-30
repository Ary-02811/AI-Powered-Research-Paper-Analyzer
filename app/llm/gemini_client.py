
import os

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


# Load local environment variables.
load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def get_api_key():
    """
    Retrieve the Gemini API key.

    Priority:
    1. Environment variable / local .env file.
    2. Streamlit Cloud Secrets.
    """

    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        return api_key

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
        if api_key:
            return api_key
    except Exception:
        pass

    raise ValueError(
        "GEMINI_API_KEY not found. "
        "Configure it in your .env file or Streamlit Secrets."
    )


def get_gemini_model():
    """
    Initialize and return the Gemini language model.
    """

    api_key = get_api_key()

    return ChatGoogleGenerativeAI(
        model=MODEL_NAME,
        api_key=api_key,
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
