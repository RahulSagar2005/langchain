from dotenv import load_dotenv
import os

from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()

# Initialize Gemini chat model
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.5
)

# 1st prompt → detailed report
template1 = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"]
)

# 2nd prompt → summary
template2 = PromptTemplate(
    template="Write a 5-line summary of the following text:\n{text}",
    input_variables=["text"]
)

# Invoke first prompt
prompt1 = template1.invoke({"topic": "black hole"})
result = model.invoke(prompt1)

# Invoke second prompt using output of first
prompt2 = template2.invoke({"text": result.content})
result1 = model.invoke(prompt2)

# Final output
print("SUMMARY:\n")
print(result1.content)
