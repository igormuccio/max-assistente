"""Experimento D isolado. A prévia local não cria um cliente de API."""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from time import monotonic

from preparar_experimento_suficiencia import FIXTURES, carregar, conferir_cobertura, resumir
from rubrica_experimento_d import revisar

ROOT = FIXTURES.parents[1]
HISTORICO = ROOT / 'logs/application/experimento_a_20261126.jsonl'
REVISAO_A = HISTORICO.with_name('experimento_a_20261126_revisao.jsonl')
RUBRICA_A = HISTORICO.with_name('experimento_a_20261126_pontuacao.py')
REPETICOES = 10
LIMITE_REQUISICOES = 240
TIMEOUT = 45
sys.path.insert(0, str(ROOT / 'src'))

from configuracao_modelos import MODELO_LUNA, opcoes_modelo

HASHES_HISTORICOS = {
    HISTORICO: '8c77402addaa7c22e4dd76be9624f5caac033306061eff24b8baec35e7c93d45',
    REVISAO_A: '66abe39caaef0ecabcb4f91430381c39d07b2f4c1c4bb278f06782b2b8036112',
    RUBRICA_A: '5c3d98b734b625cb5184f56328e1a935c48ed0cbb49bc973882ca92843605164',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ler_linhas(path):
    return [json.loads(linha) for linha in path.read_text(encoding='utf-8').splitlines()]


def verificar_comparabilidade():
    for path, esperado in HASHES_HISTORICOS.items():
        if sha256(path) != esperado:
            raise ValueError(f'Referência histórica divergente: {path.name}')
    anterior = [r for r in ler_linhas(HISTORICO) if r['braco'] == 'v2']
    conferencia = {
        ROOT / 'src/verificacao_llm.py', FIXTURES / 'regressao_suficiencia_v2.json',
        ROOT / 'tests/casos_suficiencia.v2.proposta.md',
    }
    hashes = {p.name: sha256(p) for p in conferencia}
    if any(any(linha['artefatos_sha256'].get(k) != v for k, v in hashes.items())
           for linha in anterior):
        raise ValueError('Prompt, contrato ou rubrica divergente de A v2')
    conferir_cobertura(anterior)
    conferir_cobertura([r for r in ler_linhas(REVISAO_A) if r['braco'] == 'v2'])
    casos = carregar('A')
    if (len(casos) != 20 or sum(len(c['turnos']) for c in casos) != 24
            or REPETICOES * 24 != LIMITE_REQUISICOES):
        raise ValueError('Cobertura divergente do plano aprovado de preparação')
    return casos, hashes


def custo_standard(entrada, saida, cache):
    if any(type(n) is not int or n < 0 for n in (entrada, saida, cache)) or cache > entrada:
        return None
    return ((entrada - cache) * .10 + cache * .01 + saida * .50) / 1_000_000


class ColetaInterrompida(RuntimeError):
    pass


def executar(destino, chave, *, transporte=None, base_url='https://api.openai.com/v1'):
    import httpx
    from langchain_core.exceptions import OutputParserException
    from langchain_openai import ChatOpenAI
    from openai import OpenAIError
    from pydantic import ValidationError
    from verificacao_llm import _descricao_outro_para_log, verificar_informacao_suficiente

    casos, hashes = verificar_comparabilidade()
    hashes.update({p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name('rubrica_experimento_d.py'))})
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
                    if (request.url.path != '/v1/chat/completions'
                            or body.get('model') != MODELO_LUNA
                            or body.get('reasoning_effort') != 'none'
                            or body.get('service_tier') != 'default'
                            or body.get('temperature') != 0 or body.get('stream') is not False
                            or len(body.get('tools', [])) != 1
                            or body['tools'][0]['function'].get('strict') is not True
                            or body.get('tool_choice') != {
                                'type': 'function', 'function': {'name': 'VerificacaoInformacao'},
                            }):
                        interromper.set()
                        raise ColetaInterrompida('Parâmetros enviados diferem do plano')
                    atual['parametros_enviados'] = {k: body[k] for k in (
                        'model', 'reasoning_effort', 'service_tier', 'temperature', 'stream',
                    )}
                    atual['parametros_enviados']['tool_choice'] = body.get('tool_choice')
                    atual['parametros_enviados']['strict'] = body['tools'][0]['function'].get('strict')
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
                            'conjunto': 'A', 'experimento': 'D', 'braco': 'luna-v2',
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
                            if isinstance(erro, ValidationError):
                                atual['validacao'] = [
                                    {'tipo': item['type'], 'campo': list(item['loc'])}
                                    for item in erro.errors(include_input=False, include_context=False)
                                ]
                        except (OpenAIError, httpx.HTTPError, ColetaInterrompida) as erro:
                            atual.update(resultado='api' if atual['chamadas'] else 'dependente',
                                         erro=type(erro).__name__)
                            interromper.set()
                        else:
                            atual.update(resultado='valida', saida=resposta.model_dump(mode='json'))
                        atual['latencia_ms'] = (monotonic()-inicio)*1000
                        revisar(atual, turno)
                        for campo in ('descricao_outro', 'mensagem_esclarecimento'):
                            if atual.get('saida', {}).get(campo) is not None:
                                atual['saida'][campo] = _descricao_outro_para_log(atual['saida'][campo])
                        with trava:
                            arquivo.write(json.dumps(atual, ensure_ascii=False) + '\n')
                            arquivo.flush()

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(repeticao, range(1, REPETICOES+1)))
    return not interromper.is_set()


def resumo_comparativo(path):
    verificar_comparabilidade()
    d = ler_linhas(path)
    if not d or {r.get('braco') for r in d} != {'luna-v2'}:
        raise ValueError('Registro de D ausente ou com braço incorreto')
    conferir_cobertura(d)
    a = [r for r in ler_linhas(REVISAO_A) if r['braco'] == 'v2']
    atual = resumir(d)
    usos = [r for r in d if r.get('custo_standard_usd') is not None]
    custo = sum(r['custo_standard_usd'] for r in usos)
    atual.update(custo_estimado_usd=custo if usos else None, turnos_com_custo=len(usos),
                 custo_por_classificacao_medida_usd=custo/len(usos) if usos else None,
                 tokens_cache=sum(r['tokens_cache'] for r in d if r.get('tokens_cache') is not None),
                 tokens_raciocinio=sum(r['tokens_raciocinio'] for r in d if r.get('tokens_raciocinio') is not None),
                 turnos_com_cache_reportado=sum(r.get('tokens_cache') is not None for r in d),
                 turnos_com_raciocinio_reportado=sum(r.get('tokens_raciocinio') is not None for r in d))
    for campo in ('modelo_retornado', 'snapshot', 'fingerprint', 'tier_retornado'):
        atual[f'distribuicao_{campo}'] = dict(Counter(r.get(campo) or 'indisponivel' for r in d))
    referencia = resumir(a)
    for registros, medidas in ((a, referencia), (d, atual)):
        incorretas = [r for r in registros if r['resultado'] == 'valida' and not r['suficiencia_correta']]
        medidas['falsos_positivos'] = sum(r['saida']['informacao_suficiente'] for r in incorretas)
        medidas['falsos_negativos'] = len(incorretas) - medidas['falsos_positivos']
    chaves = ('suficiencia', 'contrato', 'invalida', 'repetiu_dado', 'continuidade', 'geral_bloqueada')
    return {'historico_v2': referencia, 'luna_v2': atual, 'delta_pp': {
        k: (100 * (atual[k]['taxa'] - referencia[k]['taxa'])
            if atual[k]['taxa'] is not None and referencia[k]['taxa'] is not None else None)
        for k in chaves
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--api', action='store_true', help='Somente após autorização explícita.')
    modo.add_argument('--resumir', type=Path)
    parser.add_argument('--relatorio', type=Path)
    args = parser.parse_args()
    if args.resumir:
        print(json.dumps(resumo_comparativo(args.resumir), ensure_ascii=False, indent=2))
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
