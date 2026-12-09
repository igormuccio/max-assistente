"""Ensaio isolado de transporte. A prévia padrão não cria um cliente de API."""
import argparse
import json
import os
import sys
from pathlib import Path
from time import monotonic

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from configuracao_modelos import MODELO_LUNA, opcoes_modelo
from memoria_sessao import resumir_se_necessario
from tools.historico import buscar_historico_anterior
from verificacao_llm import verificar_grounding, verificar_informacao_suficiente

PERGUNTA = 'Qual é o horário de atendimento?'
CONTEXTO = 'O atendimento de teste funciona de segunda a sexta, das 8h às 18h.'
PENDENCIA = ('Qual é o prazo do meu pedido internacional?',)
COMPLEMENTO = 'É para Portugal.'
SOLICITACAO_HISTORICO = 'Quais foram os detalhes da entrega que relatei em uma conversa anterior?'
HISTORICO = 'Histórico sintético: o cliente relatou uma entrega na terça-feira.'
ID_SINTETICO = 42
TETO_ENTRADA = 12_000
TETO_SAIDA = 3_000
PROTOCOLO = (
    ('suficiencia_sem_pendencia', 0, False, 200, 'tool_calls'),
    ('suficiencia_com_pendencia', 0, False, 250, 'tool_calls'),
    ('decisao_com_tool', 0.3, True, 200, 'tool_calls'),
    ('decisao_sem_tool', 0.3, True, 200, 'stop'),
    ('geracao_normal', 0.3, True, 550, 'stop'),
    ('geracao_com_tool_message', 0.3, True, 550, 'stop'),
    ('grounding', 0, False, 500, 'stop'),
    ('resumo', 0, False, 550, 'stop'),
)


class EnsaioInterrompido(RuntimeError):
    pass


def executar(chave, registrar, *, transporte=None, base_url='https://api.openai.com/v1'):
    """Conserva os resultados obtidos e interrompe no primeiro erro, sem repetir."""
    atual = {}
    consumidos = {'entrada': 0, 'saida': 0}
    chamadas = 0

    def enviar(request):
        nonlocal chamadas
        if atual['chamadas'] or chamadas >= len(PROTOCOLO):
            raise EnsaioInterrompido('Limite de requisições')
        if (consumidos['entrada'] + len(request.content) > TETO_ENTRADA
                or consumidos['saida'] + atual['max_completion_tokens'] > TETO_SAIDA):
            raise EnsaioInterrompido('Reserva local de consumo insuficiente')
        atual['chamadas'] = 1
        chamadas += 1

    def receber(response):
        atual['http_status'] = response.status_code
        if not response.is_success or atual['streaming']:
            return
        response.read()
        corpo = response.json()
        atual.update(modelo_retornado=corpo.get('model'), fingerprint=corpo.get('system_fingerprint'),
                     tier_retornado=corpo.get('service_tier'))
        escolha = next(iter(corpo.get('choices', [])), {})
        atual['finish_reason'] = escolha.get('finish_reason')
        if atual['etapa'] == 'grounding':
            texto = (escolha.get('message') or {}).get('content')
            linhas = texto.strip().splitlines() if isinstance(texto, str) else []
            atual['veredito_formatado'] = bool(linhas) and linhas[-1].strip().upper() in {
                'VEREDITO: SIM', 'VEREDITO: NÃO',
            }
        uso = corpo.get('usage') or {}
        atual['uso'] = {
            'entrada': uso.get('prompt_tokens'), 'saida': uso.get('completion_tokens'),
            'cache': (uso.get('prompt_tokens_details') or {}).get('cached_tokens'),
            'raciocinio': (uso.get('completion_tokens_details') or {}).get('reasoning_tokens'),
        }

    def registrar_stream(mensagem):
        meta = mensagem.response_metadata
        uso = mensagem.usage_metadata or {}
        atual.update(modelo_retornado=meta.get('model_name'), fingerprint=meta.get('system_fingerprint'),
                     tier_retornado=meta.get('service_tier'), finish_reason=meta.get('finish_reason'))
        atual['uso'] = {
            'entrada': uso.get('input_tokens'), 'saida': uso.get('output_tokens'),
            'cache': (uso.get('input_token_details') or {}).get('cache_read'),
            'raciocinio': (uso.get('output_token_details') or {}).get('reasoning'),
        }

    mensagens_normais = [
        SystemMessage(content='Responda em português usando o contexto sintético informado.'),
        HumanMessage(content=f'{CONTEXTO}\n{PERGUNTA}'),
    ]
    mensagens_anteriores = [
        SystemMessage(content='O cliente sintético tem ID 42. Consulte o histórico apenas para assuntos anteriores.'),
        HumanMessage(content=SOLICITACAO_HISTORICO),
    ]
    mensagens_com_tool = None

    with httpx.Client(transport=transporte, timeout=45, follow_redirects=False,
                      event_hooks={'request': [enviar], 'response': [receber]}) as http:
        for etapa, temperatura, streaming, limite, termino in PROTOCOLO:
            atual = dict(etapa=etapa, modelo_solicitado=MODELO_LUNA, temperature=temperatura,
                         streaming=streaming, stream_usage=streaming, service_tier='default',
                         reasoning_effort='none', use_responses_api=False, max_retries=0,
                         timeout_s=45, max_completion_tokens=limite, chamadas=0)
            inicio = monotonic()
            try:
                modelo = ChatOpenAI(
                    **opcoes_modelo(MODELO_LUNA, temperature=temperatura, streaming=streaming),
                    max_completion_tokens=limite, service_tier='default', stream_usage=streaming,
                    max_retries=0, api_key=chave, http_client=http, base_url=base_url, http_socket_options=(),
                )
                if etapa == 'suficiencia_sem_pendencia':
                    verificar_informacao_suficiente(modelo, PERGUNTA)
                elif etapa == 'suficiencia_com_pendencia':
                    verificar_informacao_suficiente(modelo, COMPLEMENTO, PENDENCIA)
                elif etapa.startswith('decisao_'):
                    espera_tool = etapa == 'decisao_com_tool'
                    mensagens = mensagens_anteriores if espera_tool else mensagens_normais
                    resposta = modelo.bind_tools([buscar_historico_anterior]).invoke(mensagens)
                    registrar_stream(resposta)
                    if espera_tool:
                        chamadas_tool = resposta.tool_calls
                        if (len(chamadas_tool) != 1 or chamadas_tool[0]['name'] != buscar_historico_anterior.name
                                or chamadas_tool[0]['args'] != {'cliente_id': ID_SINTETICO}
                                or not chamadas_tool[0]['id'] or resposta.invalid_tool_calls):
                            raise EnsaioInterrompido('Chamada de ferramenta incompatível')
                        mensagens_com_tool = [*mensagens, resposta, ToolMessage(
                            content=HISTORICO, tool_call_id=chamadas_tool[0]['id'])]
                    elif resposta.tool_calls or resposta.invalid_tool_calls:
                        raise EnsaioInterrompido('Ferramenta inesperada na consulta geral')
                elif etapa.startswith('geracao_'):
                    mensagens = mensagens_normais if etapa == 'geracao_normal' else mensagens_com_tool
                    resposta = None
                    for chunk in modelo.stream(mensagens):
                        resposta = chunk if resposta is None else resposta + chunk
                    if resposta is None:
                        raise EnsaioInterrompido('Stream sem fragmentos')
                    registrar_stream(resposta)
                    if not isinstance(resposta.content, str) or not resposta.content.strip():
                        raise EnsaioInterrompido('Stream sem texto agregável')
                elif etapa == 'grounding':
                    verificar_grounding(modelo, PERGUNTA, CONTEXTO, 'Das 8h às 18h em dias úteis.')
                    if not atual.get('veredito_formatado'):
                        raise EnsaioInterrompido('Veredito sem formato esperado')
                else:
                    estado = {'messages': [mensagens_normais[0], *(
                        mensagem for _ in range(6) for mensagem in (
                            HumanMessage(content=PERGUNTA), AIMessage(content='Das 8h às 18h em dias úteis.')
                        )
                    )]}
                    resumir_se_necessario(estado, modelo)
                    resumo = estado['messages'][1]
                    prefixo = 'Resumo da conversa até este ponto: '
                    if (not isinstance(resumo, SystemMessage) or not resumo.content.startswith(prefixo)
                            or not resumo.content.removeprefix(prefixo).strip()):
                        raise EnsaioInterrompido('Resumo vazio')
                if atual.get('finish_reason') != termino or atual['chamadas'] != 1:
                    raise EnsaioInterrompido('Finalização incompatível')
                uso = atual.get('uso', {})
                if any(type(uso.get(campo)) is not int or uso[campo] < 0 for campo in consumidos):
                    raise EnsaioInterrompido('Uso não disponível para verificar o teto')
                for campo in consumidos:
                    consumidos[campo] += uso[campo]
                if consumidos['entrada'] > TETO_ENTRADA or consumidos['saida'] > TETO_SAIDA:
                    raise EnsaioInterrompido('Teto reportado ultrapassado')
                atual['resultado'] = 'ok'
            except Exception as erro:
                atual.update(resultado='falha', erro=type(erro).__name__)
                if type(erro.__cause__) is EnsaioInterrompido:
                    atual['motivo'] = str(erro.__cause__)
                elif isinstance(erro, EnsaioInterrompido):
                    atual['motivo'] = str(erro)
            atual['latencia_ms'] = round((monotonic() - inicio) * 1000, 2)
            registrar(atual)
            if atual['resultado'] != 'ok':
                return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', action='store_true', help='Uso real, somente após autorização.')
    parser.add_argument('--relatorio', type=Path)
    args = parser.parse_args()
    if not args.api:
        print(json.dumps({'modelo': MODELO_LUNA, 'protocolo': PROTOCOLO,
                          'teto_entrada': TETO_ENTRADA, 'teto_saida': TETO_SAIDA}, ensure_ascii=False))
        return 0
    if args.relatorio is None:
        parser.error('--api exige --relatorio')
    chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
    if not chave:
        parser.error('Credencial indisponível')
    args.relatorio.parent.mkdir(parents=True, exist_ok=True)
    with args.relatorio.open('x', encoding='utf-8') as relatorio:
        def gravar(linha):
            relatorio.write(json.dumps(linha, ensure_ascii=False) + '\n')
            relatorio.flush()
        return 0 if executar(chave, gravar) else 1


if __name__ == '__main__':
    raise SystemExit(main())
