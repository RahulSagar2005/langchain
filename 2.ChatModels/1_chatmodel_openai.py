from langchain_openai import ChatOpenAI
from dotenv import load_dotenv 
load_dotenv()
# for deterministic answere use temperature value as 0 like code genration. for creative work like jokes poem writing use temp=1.5 or above.max_completion_tokens no of words in which we wnt answere.tokens are roughly words only.
model=ChatOpenAI(model="gpt-4",temperature=0,max_completion_tokens=5)
result=model.invoke("What is the capital of India?")
print(result)