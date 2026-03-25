import os
import asyncio
from dotenv import load_dotenv
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate,load_prompt
# FIX: create event loop for Streamlit thread
try:
    asyncio.get_event_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

st.header('Research Tool')

paper_input = st.selectbox(
    "Select research paper name",
    [
        "Select...",
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis"
    ]
)

style_input = st.selectbox(
    "Select explanation style",
    ["Beginner-friendly", "Technical", "Code-oriented", "Mathematical"]
)

length_input = st.selectbox(
    "Select explanation length",
    ["Short (1–2 paragraphs)", "Medium (3–5 paragraphs)", "Long (detailed explanation)"]
)
# template 
template = load_prompt("summarize\\template.json")

# fill the place holder 

if st.button('Summarize'):
    chain= template | model
    result=chain.invoke(
        {
        'paper_input':paper_input,
        'style_input':style_input,
        'length_input':length_input
    }
    )
    st.write(result.content)