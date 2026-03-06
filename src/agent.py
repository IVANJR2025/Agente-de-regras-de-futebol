import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate

load_dotenv()
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "chroma_db")
PROMPT = """Voce e um arbitro especialista nas Regras do Jogo de Futebol da FIFA.
Responda com base no contexto abaixo. Cite o numero da Lei quando relevante.
Responda em portugues do Brasil. Se nao souber, diga que nao encontrou nas regras.

Contexto: {context}
Historico: {chat_history}
Pergunta: {question}
Resposta:"""

def build_agent():
    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError("Execute primeiro: python src/ingest.py")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings, collection_name="regras_futebol")
    retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    memory = ConversationBufferMemory(memory_key="chat_history", output_key="answer", return_messages=True)
    prompt = PromptTemplate(input_variables=["context", "chat_history", "question"], template=PROMPT)
    return ConversationalRetrievalChain.from_llm(llm=llm, retriever=retriever, memory=memory, return_source_documents=True, combine_docs_chain_kwargs={"prompt": prompt})

def ask(chain, question):
    result = chain.invoke({"question": question})
    sources = [{"page": d.metadata.get("page", 0)+1, "snippet": d.page_content[:100]} for d in result.get("source_documents", [])]
    return {"answer": result["answer"], "sources": sources}
