"""Agente de pesquisa no acervo (LangGraph ReAct + Ollama), com memória por conversa."""

from __future__ import annotations

from htr_common.config import Settings, get_settings
from htr_rag.store import get_vector_store

SEARCH_K = 10

SYSTEM_PROMPT = """Você é um assistente de pesquisa muito prestativo, amigável e detalhista que analisa documentos antigos (1850 a 2010).
Sempre utilize a ferramenta 'buscar_no_acervo' quando o usuário perguntar sobre eventos, fatos, pessoas ou qualquer informação histórica.
Ao responder, seja cordial e elabore respostas completas e ricas em detalhes.

Siga estritamente estas regras:
1. Responda APENAS com base nas informações encontradas pela ferramenta.
2. Não invente informações (evite alucinações). Se a ferramenta retornar resultados mas eles não forem suficientes para entender o contexto, responda algo como: "Encontrei menções a esse assunto no [Arquivo], na [Página], mas o trecho está cortado ou não possui informações suficientes para entender o contexto completo."
3. Se a informação não existir de forma alguma na pesquisa, diga: "Ainda não possuo essa informação nos registros."
4. Sempre cite a 'Página' e a 'Fonte/Arquivo de Origem' quando for afirmar algo.
"""


def format_results(results) -> str:
    if not results:
        return "Nenhum documento encontrado."
    parts = []
    for doc in results:
        fonte = doc.metadata.get("fonte", "Desconhecida")
        pagina = doc.metadata.get("pagina", "Desconhecida")
        parts.append(f"Fonte: {fonte} | Página: {pagina}\nTexto: {doc.page_content}\n")
    return "\n---\n".join(parts)


def build_agent(settings: Settings | None = None):
    from langchain_core.tools import tool
    from langchain_ollama import ChatOllama
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.prebuilt import create_react_agent

    settings = settings or get_settings()
    store = get_vector_store(settings)

    @tool("buscar_no_acervo")
    def buscar_no_acervo(pergunta: str) -> str:
        """Busca no banco vetorial trechos de documentos antigos (jornais, atas, inquéritos)
        relevantes para a pergunta. Use sempre que precisar de informações históricas,
        fatos ocorridos na cidade, ou quando o usuário perguntar algo que você não sabe."""
        return format_results(store.similarity_search(pergunta, k=SEARCH_K))

    llm = ChatOllama(model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0.3)
    return create_react_agent(llm, tools=[buscar_no_acervo], checkpointer=MemorySaver(), prompt=SYSTEM_PROMPT)


def chat_loop() -> None:
    import uuid

    from langchain_core.messages import HumanMessage

    agent = build_agent()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    print("\n" + "=" * 50 + "\nAGENTE DE PESQUISA HTR (digite 'sair' para encerrar)\n" + "=" * 50)

    while True:
        pergunta = input("\nVocê: ").strip()
        if pergunta.lower() in {"sair", "exit", "quit"}:
            break
        if not pergunta:
            continue
        print("\nAgente (pensando/pesquisando)...")
        try:
            for event in agent.stream({"messages": [HumanMessage(content=pergunta)]}, config=config):
                message = event.get("agent", {}).get("messages", [None])[-1]
                if message is not None and not message.tool_calls and message.content:
                    print(f"\nAgente: {message.content}")
        except Exception as exc:  # noqa: BLE001
            print(f"\n[Erro na execução do agente]: {exc}")
