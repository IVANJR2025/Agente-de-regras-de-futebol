import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "regras_futebol-1.pdf")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
# Modelo multilíngue open-source - suporta português, roda localmente
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def ingest():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF nao encontrado: {PDF_PATH}")
    # Remove colecao existente para garantir re-ingest limpo (ex: apos mudar chunk ou embeddings)
    if os.path.exists(CHROMA_PATH):
        try:
            import chromadb
            client = chromadb.PersistentClient(path=CHROMA_PATH)
            client.delete_collection("regras_futebol")
            print("Colecao anterior removida. Recriando...")
        except Exception:
            pass
    print("Carregando PDF...")
    loader = PyPDFLoader(PDF_PATH)
    pages = loader.load()
    print(f"{len(pages)} paginas carregadas.")
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""])
    docs = splitter.split_documents(pages)
    print(f"{len(docs)} chunks criados.")
    print(f"Carregando modelo de embeddings ({EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_PATH, collection_name="regras_futebol")
    print("Base vetorial salva!")

if __name__ == "__main__":
    ingest()
