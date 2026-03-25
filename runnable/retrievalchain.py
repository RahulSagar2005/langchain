import os
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings 
from langchain.vectorstores import FAISS 
from langchain.chains import RetrievalQA 
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI 
loader=TextLoader('docs.txt')
documents=loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs=text_splitter.split_documnets(documents)

vectorstore=FAISS.from_document(docs,OpenAIEmbeddings())

retriever=vectorstore.as_retriever()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
) 

qa_chain=RetrievalQA.from_chain_type(llm=llm,retriever=retriever)

query="What are the takeaways from the document?"
answer=qa_chain.run(query)

print("Answer:",answer)