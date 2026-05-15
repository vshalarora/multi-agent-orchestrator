import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = "llama-3.3-70b-versatile"

USERS = {
    "github": {
        "Vishal": {
            "token": os.getenv("GITHUB_TOKEN_USER1"),
            "username": os.getenv("GITHUB_USERNAME_USER1"),
        },
        "Ashish": {
            "token": os.getenv("GITHUB_TOKEN_USER2"),
            "username": os.getenv("GITHUB_USERNAME_USER2"),
        },
    },
    "linear": {
        "Vishal": {
            "api_key": os.getenv("LINEAR_API_KEY_USER1"),
        },
        "Ashish": {
            "api_key": os.getenv("LINEAR_API_KEY_USER2"),
        },
    },
}

KNOWN_USERS = list(USERS["github"].keys())

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set")
