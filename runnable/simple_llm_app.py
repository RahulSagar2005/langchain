import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Create a prompt template
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Suggest a catchy blog title about {topic}."
)

# Take user input
topic = input("Enter the topic: ")

# Format the prompt
formatted_prompt = prompt.format(topic=topic)

# Call the LLM
response = llm.invoke(formatted_prompt)

# Print output
print("Generated blog title:", response.content)
