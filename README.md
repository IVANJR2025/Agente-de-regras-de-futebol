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
├── .env                       # Opcional: OLLAMA_MODEL (padrão: llama3.2:1b)
└── requirements.txt
```

## Pré-requisitos

- Python 3.10+
- **Ollama** instalado e rodando (https://ollama.ai) – todo o pipeline roda localmente, sem API

## Instalação

### 1. Instale o Ollama

Baixe em https://ollama.ai e instale. Depois, baixe o modelo usado no projeto:

```bash
ollama pull llama3.2:1b
```

Outros modelos: `mistral`, `llama3.1`, `phi3:mini` – escolha conforme a RAM disponível.

### 2. Configure o projeto

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# ou: source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

Opcional: crie `.env` para definir outro modelo: `OLLAMA_MODEL=mistral` (padrão: `llama3.2:1b`)

## Uso

### 1. Ingerir o PDF (criar embeddings)

Execute **uma vez** para processar o PDF e criar a base vetorial Chroma:

```bash
python src/ingest.py
```

**Nota:** O ingest usa embeddings open-source (HuggingFace) e roda localmente – não consome API. Se já existir `chroma_db/` de uma versão anterior com OpenAI, apague a pasta antes de rodar o ingest novamente.

### 2. Chat com o agente

```bash
cd src
python chat.py
```

Digite perguntas sobre as regras (ex: "Quantos jogadores em campo?", "O que é impedimento?") e `sair` para encerrar.

## Tecnologias

- **LangChain** – orquestração de chains e memória
- **HuggingFace (sentence-transformers)** – embeddings open-source multilíngues (paraphrase-multilingual-MiniLM-L12-v2)
- **Ollama** – LLM local (llama3.2:1b, mistral, etc.) – sem custo de API
- **Chroma** – vector store local
- **PyPDF** – extração de texto do PDF

## O que pode estar faltando
- **Interface web** – Streamlit ou Gradio para uso sem terminal
- **Testes** – unitários para ingest e agent
- **.gitignore** – incluir `.env`, `chroma_db/`, `.venv/`
