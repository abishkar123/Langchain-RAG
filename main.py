import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


# Load environment variables from .env file (reliable path for Streamlit)
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

# Map GEMINI_API_KEY -> GOOGLE_API_KEY (used by langchain_google_genai)
gemini_key = os.getenv("GEMINI_API_KEY")
google_key = os.getenv("GOOGLE_API_KEY")
if gemini_key and not google_key:
    os.environ["GOOGLE_API_KEY"] = gemini_key

# Optional LangSmith tracing (enable only when key exists)
langsmith_key = os.getenv("LANGCHAIN_API_KEY")
if langsmith_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = langsmith_key


# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "{question}")
])

# Streamlit UI
st.title("Chat Assistant By Abi")

api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
if not api_key:
    st.error("Missing API key. Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) in your `.env` or environment.")
    st.stop()

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", api_key=api_key)
chain = prompt | llm | StrOutputParser()

text_input = st.text_input("Ask a question:")
if text_input:
    response = chain.invoke({"question": text_input})
    st.write(response)