import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain 
load_dotenv()
# load the llm 
llm = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)
# create the prompt template 
prompt=PromptTemplate(
    input_variables=['topic'],
    template="Suggest a catchy blog title about {topic}."
)
# create an LLMChain 
chain=LLMChain(llm=llm,prompt=prompt)
# run the chain with a specific topic 
topic=input('enter a topic:')
output=chain.run(topic)

print("Generated blog Title:",output)