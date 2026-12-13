import os
from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Add it to Streamlit Secrets or your local .env file."
    )
genai.configure(
    api_key=api_key, transport="rest"
)

model = genai.GenerativeModel(
    "gemini-flash-latest"
)

def generate_analysis(ticket, department, confidence):

    prompt = f"""
    Ticket:
    {ticket}

    Predicted Department:
    {department}

    Confidence:
    {confidence:.2%}

    Provide:
    1. Issue Summary
    2. Estimated Priority
    3. Recommended Actions

    Keep the response concise.
    """

    response = model.generate_content(prompt, request_options={"timeout": 60})

    return response.text
