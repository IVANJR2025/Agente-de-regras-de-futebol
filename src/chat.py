from agent import build_agent, ask

print("Carregando agente...")
try:
    chain = build_agent()
except FileNotFoundError as e:
    print(f"Erro: {e}")
    print("Execute primeiro: python src/ingest.py")
    exit(1)

print("Agente pronto! Digite sua pergunta ou 'sair' para encerrar.\n")

while True:
    q = input("Voce: ").strip()
    if not q:
        continue
    if q.lower() in ["sair", "exit"]:
        break
    try:
        result = ask(chain, q)
        print(f"\nAgente: {result['answer']}")
        for s in result.get("sources", [])[:3]:
            print(f"  [Pagina {s['page']}]: {s['snippet']}...")
    except Exception as e:
        print(f"\nErro ao processar: {e}")
    print()
