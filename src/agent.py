import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

load_dotenv()
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
# Deve ser o mesmo modelo usado no ingest.py
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Modelo Ollama. llama3.2:1b e leve mas limitado; mistral (7B) da respostas melhores.
# Rode "ollama pull mistral" e defina OLLAMA_MODEL=mistral no .env para melhor qualidade.
LLM_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
PROMPT = """Voce e um arbitro das Regras do Jogo da FIFA. O contexto abaixo contem trechos das regras oficiais, com indicacao da Lei (ex: [Lei 12 - Faltas]).

INSTRUCOES:
1. Responda DIRETAMENTE a pergunta do usuario. Nao invente nem desvie do assunto.
2. Use SOMENTE informacao do contexto. Se o contexto tiver a resposta, extraia e explique. Cite a Lei (ex: Lei 12).
3. So diga "nao encontrei" se o contexto nao tiver NENHUMA informacao sobre o que foi perguntado.
4. Responda em portugues do Brasil, de forma clara e objetiva.

Contexto (cada trecho indica a Lei entre colchetes):
{context}

Historico: {chat_history}
Pergunta: {question}

Resposta:"""

def build_agent():
    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError("Execute primeiro: python src/ingest.py")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings, collection_name="regras_futebol")
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 5})
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    memory = ConversationBufferMemory(memory_key="chat_history", output_key="answer", return_messages=True)
    prompt = PromptTemplate(input_variables=["context", "chat_history", "question"], template=PROMPT)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        rephrase_question=False,  # Usa a pergunta original na busca (evita perda de contexto como "atacante")
        combine_docs_chain_kwargs={"prompt": prompt},
    )

def ask(chain, question):
    result = chain.invoke({"question": question})
    sources = [
        {
            "page": d.metadata.get("page", 0) + 1,
            "lei": d.metadata.get("lei", ""),
            "snippet": d.page_content[:120].replace("\n", " "),
        }
        for d in result.get("source_documents", [])
    ]
    return {"answer": result["answer"], "sources": sources}
