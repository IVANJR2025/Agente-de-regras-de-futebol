# Agente de Regras de Futebol

Agente RAG (Retrieval-Augmented Generation) com LangChain para responder perguntas sobre as regras oficiais do futebol da FIFA. Projeto de pós-graduação em IA.

## Estrutura

```
├── data/
│   └── regras_futebol-1.pdf   # PDF com as regras (embeddings)
├── src/
│   ├── ingest.py              # Processa o PDF e cria a base vetorial
│   ├── agent.py               # Agente RAG com memória conversacional
│   └── chat.py                # Interface de chat
├── chroma_db/                 # Base vetorial (gerada pelo ingest)
├── .env                       # OPENAI_API_KEY (não versionar!)
└── requirements.txt
```

## Pré-requisitos

- Python 3.10+
- Chave API da OpenAI (com quota disponível para embeddings e chat)

## Instalação

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# ou: source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

Crie um arquivo `.env` na raiz do projeto:

```
OPENAI_API_KEY=sua_chave_aqui
```

## Uso

### 1. Ingerir o PDF (criar embeddings)

Execute **uma vez** para processar o PDF e criar a base vetorial Chroma:

```bash
python src/ingest.py
```

**Nota:** O ingest consome tokens da API OpenAI para gerar embeddings. Se aparecer erro 429 (quota excedida), verifique seu plano em platform.openai.com.

### 2. Chat com o agente

```bash
cd src
python chat.py
```

Digite perguntas sobre as regras (ex: "Quantos jogadores em campo?", "O que é impedimento?") e `sair` para encerrar.

## Tecnologias

- **LangChain** – orquestração de chains e memória
- **LangChain OpenAI** – embeddings (text-embedding-3-small) e LLM (gpt-4o-mini)
- **Chroma** – vector store local
- **PyPDF** – extração de texto do PDF

## O que pode estar faltando

- **Embeddings locais** – alternativa com `sentence-transformers` para evitar custo/quota da OpenAI no ingest
- **Interface web** – Streamlit ou Gradio para uso sem terminal
- **Testes** – unitários para ingest e agent
- **.gitignore** – incluir `.env`, `chroma_db/`, `.venv/`
