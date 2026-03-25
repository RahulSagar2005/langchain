import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableSequence

# Load environment variables
load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Prompt template
prompt = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"]
)

# Output parser
parser = StrOutputParser()

#prompt 2
prompt2=PromptTemplate(
    template='Explain the followig joke-{text}',
    input_variables=['text']
)
# Create runnable sequence (FIXED)
chain = RunnableSequence(prompt, model, parser,prompt2,model,parser)

# Invoke the chain
print(chain.invoke({"topic": "AI"}))
