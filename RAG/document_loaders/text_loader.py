from langchain_community.document_loaders import TextLoader
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()
prompt=PromptTemplate(
    template='Write the  summarry for the following poem-\n{poem}',
    input_variables=['poem']
)
parser=StrOutputParser()
model = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)  
loader=TextLoader('cricket.txt',encoding='utf-8')

docs=loader.load()
print(type(docs))
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

chain=prompt | model | parser
print(chain.invoke({'poem':docs[0].page_content}))