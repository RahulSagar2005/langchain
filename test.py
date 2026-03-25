from langchain_experimental.text_splitter import SemanticChunker
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

chunker = SemanticChunker(embeddings)

docs = chunker.create_documents([
    "Deep learning uses neural networks. IPL is a cricket league. Terrorism affects peace."
])

for d in docs:
    print(d.page_content)
