from datetime import datetime, timedelta
from typing import Annotated
from langchain_core.tools import InjectedToolArg, tool

from db.models import Mensagem, Conversa
from db.session import obter_session

LIMITE_MENSAGENS = 150
ORCAMENTO_CARACTERES = 6000

@tool
def buscar_historico_anterior(cliente_id: Annotated[int, InjectedToolArg]) -> str:
    """Busca o histórico de conversas anteriores deste cliente, quando ele parece estar retomando um assunto já discutido antes (ex: 'e como ficou meu problema?', 'vocês resolveram aquilo?')."""

    texto, _ = consultar_historico_autorizado(cliente_id)
    return texto


def consultar_historico_autorizado(cliente_id):
    _, texto, evidencias = projetar_historico_autorizado(
        cliente_id, insercao_corrente=None, falas_projetadas={})
    return texto, evidencias


def projetar_historico_autorizado(cliente_id, *, insercao_corrente, falas_projetadas):
    """Retorna a memória original e a projeção autorizada para o turno."""
    janela_data = datetime.now() - timedelta(days=30)

    with obter_session() as session:
        mensagens_recentes = (
            session.query(Mensagem)
            .join(Conversa)
            .filter(Conversa.cliente_id == cliente_id)
            .filter(Mensagem.enviada_em >= janela_data)
            .order_by(Mensagem.enviada_em.desc(), Mensagem.id.desc())
            .limit(LIMITE_MENSAGENS)
            .all()
        )

        if not mensagens_recentes:
            vazio = "Nenhum histórico de conversa anterior encontrado nos últimos 30 dias."
            return vazio, vazio, ()

        originais = []
        linhas = []
        evidencias = []
        total_caracteres = 0
        for posicao, msg in enumerate(mensagens_recentes):
            linha = f"[{msg.enviada_em.strftime('%d/%m %H:%M')}] {msg.remetente}: {msg.conteudo}\n"
            if posicao and total_caracteres + len(linha) > ORCAMENTO_CARACTERES:
                break
            # A projeção não altera a janela original nem repõe registros omitidos.
            total_caracteres += len(linha)
            originais.append(linha)
            if (msg.id == insercao_corrente
                    or (msg.remetente == 'cliente' and falas_projetadas.get(msg.id) == msg.conteudo)):
                continue
            linhas.append(linha)
            evidencias.append((msg.id, msg.remetente, msg.conteudo))

        original = "".join(reversed(originais))
        projetado = "".join(reversed(linhas)) or "Nenhum registro histórico adicional neste turno."
        return original, projetado, tuple(reversed(evidencias))