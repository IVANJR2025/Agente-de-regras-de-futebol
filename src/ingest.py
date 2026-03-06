import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "regras_futebol-1.pdf")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")

def ingest():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF nao encontrado: {PDF_PATH}")
    print("Carregando PDF...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    print(f"{len(pages)} paginas carregadas.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.split_documents(pages)
    print(f"{len(docs)} chunks criados.")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_PATH, collection_name="regras_futebol")
    print("Base vetorial salva!")

if __name__ == "__main__":
    ingest()
