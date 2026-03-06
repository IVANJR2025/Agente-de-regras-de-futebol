"""Script para verificar se o retrieval esta funcionando - mostra o que e recuperado para uma pergunta."""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    if not os.path.exists(CHROMA_PATH):
        print("ERRO: chroma_db nao existe. Execute: python src/ingest.py")
        return
    print("Carregando base vetorial...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings, collection_name="regras_futebol")
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    pergunta = "atacante pode tocar a bola com a mao?"
    print(f"\nPergunta de teste: {pergunta}\n")
    print("=" * 60)
    docs = retriever.invoke(pergunta)
    print(f"Documentos recuperados: {len(docs)}\n")
    for i, doc in enumerate(docs, 1):
        lei = doc.metadata.get("lei", "")
        pg = doc.metadata.get("page", "?")
        pg = pg + 1 if isinstance(pg, int) else pg
        print(f"--- Doc {i} [Pag {pg}] {lei} ---")
        print(doc.page_content[:400] + "..." if len(doc.page_content) > 400 else doc.page_content)
        print()

if __name__ == "__main__":
    main()
