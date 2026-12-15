import json
import logging
from time import monotonic

import httpx
import tiktoken
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableBinding
from openai import OpenAIError

LIMIAR_MENSAGENS = 10
MENSAGENS_RECENTES_MANTIDAS = 4
LIMITE_ENTRADA = 12_288
MARGEM_ESTIMATIVA = 2_048
RESERVA_CONCLUSAO = 2_048
ENVELOPE_OPERACIONAL = LIMITE_ENTRADA + MARGEM_ESTIMATIVA + RESERVA_CONCLUSAO
LIMITE_SAIDA_RESUMO = 768
TIMEOUT_RESUMO = 10
PREFIXO_RESUMO = 'Resumo da conversa até este ponto: '

logger = logging.getLogger('max.memoria')


def _sequencia_valida(mensagens):
    pendentes = set()
    for mensagem in mensagens:
        if isinstance(mensagem, ToolMessage):
            if mensagem.tool_call_id not in pendentes:
                return False
            pendentes.remove(mensagem.tool_call_id)
        elif pendentes:
            return False
        elif isinstance(mensagem, AIMessage):
            ids = [chamada.get('id') for chamada in mensagem.tool_calls]
            pendentes = set(ids)
            if mensagem.invalid_tool_calls or not all(ids) or len(pendentes) != len(ids):
                return False
    return not pendentes


def contexto_admissivel(modelo, entrada, *, stream=False):
    """Estima o corpo Chat Completions com o serializador da versão instalada."""
    if isinstance(entrada, list) and not _sequencia_valida(entrada):
        return False
    opcoes = {}
    if isinstance(modelo, RunnableBinding):
        opcoes = modelo.kwargs.copy()
        modelo = modelo.bound
    if stream:
        opcoes['stream'] = True
    # O wrapper de streaming pode solicitar o chunk de uso no transporte.
    if (stream or getattr(modelo, 'streaming', False)) and getattr(modelo, 'stream_usage', False):
        opcoes.setdefault('stream_options', {'include_usage': True})
    try:
        payload = modelo._get_request_payload(entrada, **opcoes)
        if not isinstance(payload.get('messages'), list):
            return False
        corpo = json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        tokens = tiktoken.get_encoding('o200k_base').encode_ordinary(corpo)
    except (AttributeError, KeyError, TypeError, ValueError, OSError, httpx.HTTPError):
        return False
    return len(tokens) <= LIMITE_ENTRADA


def _formatar_mensagens_para_resumo(mensagens):
    linhas = []
    for m in mensagens:
        if isinstance(m, HumanMessage):
            linhas.append(f'Cliente: {m.content}')
        elif isinstance(m, AIMessage) and m.content:
            linhas.append(f'Max: {m.content}')
        elif isinstance(m, ToolMessage):
            linhas.append(f'[Resultado de ferramenta]: {m.content}')
    return '\n'.join(linhas)


def resumir_se_necessario(estado, llm_resumo, *, aceitar_contexto=None):
    mensagens = estado['messages']
    contaveis = [i for i, m in enumerate(mensagens[1:], 1) if isinstance(m, (HumanMessage, AIMessage))]
    if len(contaveis) <= LIMIAR_MENSAGENS:
        return

    inicio = monotonic()
    resposta = None
    codigo = 'sequencia_invalida'
    if _sequencia_valida(mensagens):
        # Um corte em HumanMessage/AIMessage nunca atravessa os resultados
        # contíguos de uma chamada se a sequência original for válida.
        corte = contaveis[-MENSAGENS_RECENTES_MANTIDAS]
        anteriores = mensagens[1:corte]
        anterior = ''
        if (isinstance(anteriores[0], SystemMessage) and isinstance(anteriores[0].content, str)
                and anteriores[0].content.startswith(PREFIXO_RESUMO)):
            anterior = anteriores.pop(0).content.removeprefix(PREFIXO_RESUMO)
        texto = _formatar_mensagens_para_resumo(anteriores)
        prompt = f"""Atualize o resumo da conversa de suporte entre um cliente e o Max. Preserve fatos, decisões e pendências relevantes com respaldo. Dê prioridade às correções explícitas mais recentes do cliente e preserve conflitos ainda não resolvidos. Seja conciso e não invente informações.
Distinga preferências e decisões declaradas pelo cliente de informações gerais. Preserve as preferências e decisões ainda válidas do resumo anterior, mesmo quando o mesmo tema reaparecer como consulta geral. Não marque uma pergunta como pendente só porque sua resposta não aparece no trecho a compactar.

Resumo anterior:
{anterior or '(nenhum)'}

Mensagens antigas a compactar:
{texto}

Resumo atualizado:"""
        codigo = 'entrada_resumo_excedida_ou_indeterminada'
        if contexto_admissivel(llm_resumo, prompt):
            try:
                resposta = llm_resumo.invoke(prompt)
            except (OpenAIError, httpx.HTTPError) as erro:
                codigo = type(erro).__name__
            else:
                conteudo = getattr(resposta, 'content', None)
                metadados = getattr(resposta, 'response_metadata', {})
                codigo = 'saida_resumo_invalida'
                if (isinstance(conteudo, str) and conteudo.strip()
                        and isinstance(metadados, dict) and metadados.get('finish_reason') == 'stop'
                        and not getattr(resposta, 'additional_kwargs', {}).get('refusal')
                        and not getattr(resposta, 'tool_calls', [])
                        and not getattr(resposta, 'invalid_tool_calls', [])):
                    candidata = [mensagens[0], SystemMessage(content=PREFIXO_RESUMO + conteudo.strip()),
                                 *mensagens[corte:]]
                    codigo = 'contexto_compactado_excedido_ou_indeterminado'
                    cabe = (aceitar_contexto(candidata) if aceitar_contexto is not None
                            else contexto_admissivel(llm_resumo, candidata))
                    if cabe:
                        estado['messages'] = candidata
                        codigo = 'ok'

    falhas = 0 if codigo == 'ok' else estado.get('falhas_resumo_consecutivas', 0) + 1
    estado['falhas_resumo_consecutivas'] = falhas
    uso = getattr(resposta, 'usage_metadata', None) or {}
    logger.log(logging.INFO if codigo == 'ok' else logging.WARNING,
               'resumo resultado=%s falhas_consecutivas=%d latencia_ms=%.1f entrada=%s saida=%s',
               codigo, falhas, (monotonic() - inicio) * 1000,
               uso.get('input_tokens'), uso.get('output_tokens'))
