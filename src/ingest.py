"""Ingest do PDF das regras FIFA: chunking por seções (Leis) com metadados e embeddings."""
import os
import re
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()
PDF_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "regras_futebol-1.pdf")
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Padrões para detectar seções (Leis) no PDF das regras FIFA
LEI_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:Lei|LEI|Law)\s*(\d+)\s*[:\-]?\s*([^\n]*)",
    re.IGNORECASE
)
# Alternativa: "12. Faltas" ou "12 - Faltas"
LEI_ALT_PATTERN = re.compile(
    r"(?:^|\n)\s*(\d{1,2})\.\s+([A-Za-zÀ-ÿ][^\n]{5,60})"
)


def _extract_sections_from_pages(pages: list) -> list[tuple[str, int, str]]:
    """
    Extrai seções (Lei X - Título) do texto das páginas.
    Retorna lista de (texto_da_secao, pagina, lei_titulo).
    """
    # Concatena páginas preservando onde cada página começa
    full_parts = []
    for i, page in enumerate(pages):
        text = page.page_content
        page_num = page.metadata.get("page", i)
        full_parts.append((text, page_num))

    full_text = "\n\n".join(p[0] for p in full_parts)
    # Mapa: posição no texto -> número da página (aproximado)
    def _page_at_pos(pos: int) -> int:
        cumul = 0
        for j, (t, pn) in enumerate(full_parts):
            cumul += len(t) + 2
            if pos < cumul:
                return pn
        return full_parts[-1][1] if full_parts else 0

    # Encontra todos os inícios de Lei no texto
    matches = list(LEI_PATTERN.finditer(full_text))
    if not matches:
        matches = list(LEI_ALT_PATTERN.finditer(full_text))

    if not matches:
        return []

    sections = []
    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
        section_text = full_text[start:end].strip()
        if len(section_text) < 50:
            continue
        lei_num = match.group(1)
        lei_title = (match.group(2) or "").strip()[:80] if match.lastindex >= 2 else ""
        lei_label = f"Lei {lei_num}"
        if lei_title:
            lei_label += f" - {lei_title}"
        page_num = _page_at_pos(start)
        sections.append((section_text, page_num, lei_label))

    return sections


def _chunk_sections_with_metadata(sections: list[tuple[str, int, str]]) -> list[Document]:
    """
    Divide cada seção em chunks com overlap generoso e adiciona metadados.
    Cada chunk recebe prefixo da seção para melhor contexto na busca.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=280,  # Overlap maior para preservar contexto entre chunks
        separators=["\n\n", "\n", ". ", "; ", " ", ""],
        length_function=len,
    )
    docs = []

    for section_text, page_num, lei_label in sections:
        chunks = splitter.split_text(section_text)
        for chunk in chunks:
            if not chunk.strip():
                continue
            # Prefixo com seção para embeddings e LLM saberem o contexto
            prefixed_content = f"[{lei_label}]\n\n{chunk}"
            doc = Document(
                page_content=prefixed_content,
                metadata={
                    "page": page_num,
                    "lei": lei_label,
                    "source": "regras_futebol",
                },
            )
            docs.append(doc)

    return docs


def ingest():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF nao encontrado: {PDF_PATH}")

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

    sections = _extract_sections_from_pages(pages)
    if len(sections) == 0:
        # Fallback: sem seções claras, usa chunking tradicional
        print("Estrutura por Leis nao detectada. Usando chunking padrao com metadados...")
        full_text = "\n\n".join(p.page_content for p in pages)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=280,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_text(full_text)
        docs = []
        for i, chunk in enumerate(chunks):
            if chunk.strip():
                page_est = (i * len(pages)) // max(len(chunks), 1)
                doc = Document(
                    page_content=chunk,
                    metadata={"page": page_est, "lei": "Regras", "source": "regras_futebol"},
                )
                docs.append(doc)
    else:
        print(f"{len(sections)} secoes (Leis) detectadas.")
        docs = _chunk_sections_with_metadata(sections)

    print(f"{len(docs)} chunks criados (overlap=280, chunk_size=1000).")
    print(f"Carregando modelo de embeddings ({EMBEDDING_MODEL})...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    Chroma.from_documents(docs, embeddings, persist_directory=CHROMA_PATH, collection_name="regras_futebol")
    print("Base vetorial salva!")


if __name__ == "__main__":
    ingest()
