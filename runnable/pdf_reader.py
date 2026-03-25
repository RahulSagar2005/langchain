import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="models/gemini-flash-latest",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# Load the document
loader = TextLoader("docs.txt", encoding="utf-8")
documents = loader.load()

# Split the text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# Create embeddings (FREE, no API key needed)
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store embeddings in FAISS
vectorstore = FAISS.from_documents(docs, embeddings)

# Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Query
query = "What are the key takeaways from the document?"

# Retrieve relevant documents
retrieved_docs = retriever.get_relevant_documents(query)

# Combine retrieved text
retrieved_text = "\n\n".join(doc.page_content for doc in retrieved_docs)

# Prompt for Gemini
prompt = f"""
Based on the following context, answer the question clearly.

Context:
{retrieved_text}

Question:
{query}
"""

# Invoke the LLM
response = llm.invoke(prompt)

# Print the answer
print("Answer:\n", response.content)
