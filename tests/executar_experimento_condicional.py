"""Referência isolada de suficiência com transporte condicional e Luna sem raciocínio."""
import argparse
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from time import monotonic

from executar_experimento_d import (
    FIXTURES, HASHES_HISTORICOS, LIMITE_REQUISICOES, MODELO_LUNA,
    REPETICOES, ROOT, TIMEOUT, ColetaInterrompida, carregar, conferir_cobertura,
    custo_standard, ler_linhas, opcoes_modelo, resumir, revisar, sha256,
)
from diagnostico_transporte import diagnosticar, observar, projetar

HISTORICO_D = ROOT / 'logs/application/experimento_d_luna.jsonl'
ARQUIVO_D = FIXTURES / 'historico_d/verificacao_llm.py'


def verificar_comparabilidade():
    hashes_historicos = HASHES_HISTORICOS | {
        HISTORICO_D: 'f7ae426123852a559722d421448810bb2c7832322ad6ae72f158eff5772579a4',
    }
    for path, esperado in hashes_historicos.items():
        if sha256(path) != esperado:
            raise ValueError(f'Referência histórica divergente: {path.name}')
    for linha in (ARQUIVO_D.parent / 'sha256.txt').read_text().splitlines():
        esperado, caminho = linha.split(maxsplit=1)
        if sha256(ROOT / caminho) != esperado:
            raise ValueError(f'Artefato histórico divergente: {caminho}')
    paths = (ARQUIVO_D, FIXTURES / 'regressao_suficiencia_v2.json',
             ROOT / 'tests/casos_suficiencia.v2.proposta.md')
    hashes = {path.name: sha256(path) for path in paths}
    referencia = ler_linhas(HISTORICO_D)
    conferir_cobertura(referencia)
    if any(any(r['artefatos_sha256'].get(k) != v for k, v in hashes.items()) for r in referencia):
        raise ValueError('Artefatos divergentes de D')
    casos = carregar('A')
    if len(casos) != 20 or REPETICOES * sum(len(c['turnos']) for c in casos) != LIMITE_REQUISICOES:
        raise ValueError('Cobertura divergente do plano')
    for path in (ROOT / 'src/verificacao_llm.py', Path(__file__),
                 Path(__file__).with_name('diagnostico_transporte.py')):
        hashes[str(path.relative_to(ROOT))] = sha256(path)
    return casos, hashes


def executar(destino, chave, *, transporte=None, base_url='https://api.openai.com/v1'):
    import httpx
    from langchain_core.exceptions import OutputParserException
    from langchain_openai import ChatOpenAI
    from openai import OpenAIError
    from pydantic import ValidationError
    from verificacao_llm import _VerificacaoComPendencia, _VerificacaoSemPendencia
    from verificacao_llm import verificar_informacao_suficiente

    casos, hashes = verificar_comparabilidade()
    trava = Lock()
    interromper = Event()
    enviadas = 0

    with destino.open('x', encoding='utf-8') as arquivo:
        def repeticao(numero):
            atual = {}

            def enviar(request):
                nonlocal enviadas
                with trava:
                    if interromper.is_set() or atual['chamadas'] or enviadas >= LIMITE_REQUISICOES:
                        raise ColetaInterrompida('Envio bloqueado antes da rede')
                    body = json.loads(request.content)
                    schema = _VerificacaoComPendencia if atual['continuidade_aplicavel'] else _VerificacaoSemPendencia
                    funcao = (body.get('tools') or [{}])[0].get('function', {})
                    parametros = funcao.get('parameters', {})
                    if (request.url.path != '/v1/chat/completions'
                            or body.get('model') != MODELO_LUNA
                            or body.get('reasoning_effort') != 'none'
                            or body.get('service_tier') != 'default'
                            or body.get('temperature') != 0 or body.get('stream') is not False
                            or len(body.get('tools', [])) != 1
                            or funcao.get('strict') is not True
                            or funcao.get('name') != schema.__name__
                            or set(parametros.get('properties', {})) != set(schema.model_fields)
                            or set(parametros.get('required', [])) != set(schema.model_fields)
                            or parametros.get('additionalProperties') is not False
                            or body.get('parallel_tool_calls') is not False
                            or body.get('tool_choice') != {
                                'type': 'function', 'function': {'name': schema.__name__},
                            }):
                        interromper.set()
                        raise ColetaInterrompida('Parâmetros enviados diferem do plano')
                    atual['parametros_enviados'] = {k: body[k] for k in (
                        'model', 'reasoning_effort', 'service_tier', 'temperature', 'stream',
                    )}
                    atual['parametros_enviados']['tool_choice'] = body.get('tool_choice')
                    atual['parametros_enviados']['strict'] = body['tools'][0]['function'].get('strict')
                    atual['parametros_enviados']['parallel_tool_calls'] = body['parallel_tool_calls']
                    atual['chamadas'] = 1
                    enviadas += 1

            def receber(response):
                atual['status'] = response.status_code
                if not response.is_success:
                    interromper.set()
                    return
                response.read()
                try:
                    bruto = response.json()
                except ValueError:
                    interromper.set()
                    raise ColetaInterrompida('Resposta HTTP sem envelope JSON') from None
                if not isinstance(bruto, dict) or not isinstance(bruto.get('choices'), list):
                    interromper.set()
                    raise ColetaInterrompida('Envelope Chat Completions inválido')
                ferramenta = atual['parametros_enviados']['tool_choice']['function']['name']
                atual['projecao_transporte'] = observar(bruto, ferramenta)
                uso = bruto.get('usage') or {}
                retornado = bruto.get('model')
                atual.update(
                    modelo_retornado=retornado,
                    snapshot=retornado if retornado and re.search(r'\d{4}-\d{2}-\d{2}$', retornado) else None,
                    fingerprint=bruto.get('system_fingerprint'), tier_retornado=bruto.get('service_tier'),
                    tokens_entrada=uso.get('prompt_tokens'), tokens_saida=uso.get('completion_tokens'),
                    tokens_cache=(uso.get('prompt_tokens_details') or {}).get('cached_tokens'),
                    tokens_raciocinio=(uso.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                    motivo_termino=next((x.get('finish_reason') for x in bruto.get('choices', [])), None),
                )
                atual['custo_standard_usd'] = custo_standard(
                    atual['tokens_entrada'], atual['tokens_saida'], atual['tokens_cache']
                )

            with httpx.Client(transport=transporte, timeout=TIMEOUT, follow_redirects=False,
                              event_hooks={'request': [enviar], 'response': [receber]}) as http:
                modelo = ChatOpenAI(
                    **opcoes_modelo(MODELO_LUNA, temperature=0), service_tier='default',
                    max_retries=0, timeout=TIMEOUT, api_key=chave, base_url=base_url, http_client=http,
                    http_socket_options=(),
                )
                for caso in casos:
                    for indice, turno in enumerate(caso['turnos'], 1):
                        if interromper.is_set():
                            return
                        atual = {
                            'conjunto': 'A', 'experimento': 'transporte-condicional', 'braco': 'luna-none',
                            'repeticao': numero, 'caso': caso['id'], 'categoria': caso['categoria'],
                            'turno': indice, 'consulta_geral': turno['consulta_geral'],
                            'continuidade_aplicavel': bool(turno['pendencia']), 'chamadas': 0,
                            'modelo_solicitado': MODELO_LUNA, 'timeout_s': TIMEOUT, 'max_retries': 0,
                            'artefatos_sha256': hashes,
                        }
                        inicio = monotonic()
                        try:
                            resposta = verificar_informacao_suficiente(
                                modelo, turno['pergunta'], tuple(turno['pendencia'])
                            )
                        except (ValidationError, OutputParserException, ValueError) as erro:
                            atual.update(resultado='estrutural', erro=type(erro).__name__)
                            atual['diagnostico'] = diagnosticar(erro, atual.get('projecao_transporte', {}))
                        except (OpenAIError, httpx.HTTPError, ColetaInterrompida) as erro:
                            atual.update(resultado='api' if atual['chamadas'] else 'dependente',
                                         erro=type(erro).__name__)
                            atual['diagnostico'] = {'etapa': 'transporte', 'codigo': type(erro).__name__,
                                                     'regra': None}
                            interromper.set()
                        else:
                            atual.update(resultado='valida', saida=resposta.model_dump(mode='json'))
                        atual['latencia_ms'] = (monotonic()-inicio)*1000
                        revisar(atual, turno)
                        if 'saida' in atual:
                            atual['saida'] = projetar(atual['saida'])
                        with trava:
                            arquivo.write(json.dumps(atual, ensure_ascii=False) + '\n')
                            arquivo.flush()

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(repeticao, range(1, REPETICOES+1)))
    return not interromper.is_set()


def resumo(path):
    verificar_comparabilidade()
    linhas = ler_linhas(path)
    conferir_cobertura(linhas)
    if {r['braco'] for r in linhas} != {'luna-none'}:
        raise ValueError('Braço inesperado')
    medidas = resumir(linhas)
    com_custo = [r['custo_standard_usd'] for r in linhas if r.get('custo_standard_usd') is not None]
    custo = sum(com_custo) if com_custo else None
    medidas.update(
        custo_estimado_usd=custo, turnos_com_custo=len(com_custo),
        custo_por_classificacao_medida_usd=custo / len(com_custo) if com_custo else None,
        diagnosticos=dict(Counter(r['diagnostico']['codigo'] for r in linhas if 'diagnostico' in r)),
        por_pendencia={},
        falsos_positivos=sum(r['resultado'] == 'valida' and not r['suficiencia_correta']
                             and r['saida']['informacao_suficiente'] for r in linhas),
        falsos_negativos=sum(r['resultado'] == 'valida' and not r['suficiencia_correta']
                             and not r['saida']['informacao_suficiente'] for r in linhas),
    )
    for chave in ('tokens_cache', 'tokens_raciocinio'):
        valores = [r[chave] for r in linhas if r.get(chave) is not None]
        medidas[chave] = sum(valores) if valores else None
        medidas[f'{chave}_observacoes'] = len(valores)
    for chave in ('modelo_retornado', 'snapshot', 'fingerprint', 'tier_retornado'):
        medidas[chave] = dict(Counter(r.get(chave) or 'indisponivel' for r in linhas))
    for pendencia in (False, True):
        estrato = resumir([r for r in linhas if r['continuidade_aplicavel'] is pendencia])
        medidas['por_pendencia'][str(pendencia)] = {
            k: estrato[k] for k in ('suficiencia', 'contrato', 'invalida', 'continuidade', 'chamadas',
                                   'latencia_media_ms', 'latencia_p95_ms')
        }
    referencia = resumir(ler_linhas(HISTORICO_D))
    metricas = ('suficiencia', 'contrato', 'invalida', 'repetiu_dado', 'continuidade', 'geral_bloqueada')
    return {'referencia_d': {k: referencia[k] for k in metricas}, 'condicional_none': medidas,
            'delta_pp': {k: 100 * (medidas[k]['taxa'] - referencia[k]['taxa'])
                         if medidas[k]['taxa'] is not None else None for k in metricas}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--api', action='store_true', help='Somente após autorização explícita.')
    modo.add_argument('--resumir', type=Path)
    parser.add_argument('--relatorio', type=Path)
    args = parser.parse_args()
    if args.resumir:
        print(json.dumps(resumo(args.resumir), ensure_ascii=False, indent=2))
        return 0
    if not args.api:
        casos, hashes = verificar_comparabilidade()
        print(json.dumps({'roteiros':len(casos), 'repeticoes':REPETICOES,
                          'limite_requisicoes':LIMITE_REQUISICOES, 'artefatos_sha256':hashes}))
        return 0
    if args.relatorio is None:
        parser.error('--api exige --relatorio')
    chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
    if not chave:
        parser.error('Credencial indisponível')
    args.relatorio.parent.mkdir(parents=True, exist_ok=True)
    return 0 if executar(args.relatorio, chave) else 1


if __name__ == '__main__':
    raise SystemExit(main())
