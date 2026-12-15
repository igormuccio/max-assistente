"""Plano congelado e execução isolada mediante cliente explicitamente injetado."""
import hashlib
import itertools
import json
from pathlib import Path
from time import monotonic

import httpx
from langchain_openai import ChatOpenAI

from contexto_experimental import montar_recorte
from verificacao_llm import FalhaSaidaSuficiencia, verificar_informacao_suficiente

RAIZ = Path(__file__).resolve().parents[1]
FIXTURE = RAIZ / 'tests/fixtures/suficiencia_contextual.json'
MANIFESTO = RAIZ / 'tests/fixtures/suficiencia_contextual.sha256.json'
MODELO = dict(model='gpt-6-luna', temperature=0, use_responses_api=False,
              reasoning_effort='none', timeout=10, max_retries=0,
              include_response_headers=True)
ORDENS = tuple(itertools.permutations('ABC'))


def verificar_manifesto():
    for caminho, sha in json.loads(MANIFESTO.read_text()).items():
        if hashlib.sha256((RAIZ / caminho).read_bytes()).hexdigest() != sha:
            raise ValueError(f'Artefato divergente: {caminho}')


def plano():
    casos = json.loads(FIXTURE.read_text())
    assert len(casos) == 24 and len({c['id'] for c in casos}) == 24
    for repeticao in range(1, 4):
        for i, caso in enumerate(casos):
            ordem = ORDENS[(i + repeticao - 1) % len(ORDENS)]
            for braco in ordem:
                yield repeticao, caso, braco


def coletar(modelo, registrar):
    """Cliente controlado pelo chamador, com zero retries de transporte."""
    verificar_manifesto()
    for repeticao, caso, braco in plano():
        recorte = montar_recorte(caso['falas']) if braco != 'A' else None
        uso = {}
        inicio = monotonic()
        try:
            resposta = verificar_informacao_suficiente(
                modelo, caso['pergunta'], tuple(caso['pendencia']),
                recorte=recorte, referencias=braco == 'C', telemetria=uso,
            )
            registro = {'saida': resposta.model_dump(mode='json')}
        except FalhaSaidaSuficiencia as erro:
            registro = {'erro': erro.codigo}
        except Exception as erro:
            registrar(dict(erro=type(erro).__name__, repeticao=repeticao, caso=caso['id'],
                           braco=braco, segundos=monotonic()-inicio))
            raise
        consumo = {k: v for k, v in uso.items() if k != 'headers_retry'}
        indefinido = any(type(consumo.get(k)) is not int or consumo[k] < 0
                         for k in ('input_tokens', 'output_tokens'))
        custo = None
        if not indefinido:
            entrada, saida = consumo['input_tokens'], consumo['output_tokens']
            cache = (consumo.get('input_token_details') or {}).get('cache_read')
            desconto = cache if type(cache) is int and 0 <= cache <= entrada else 0
            custo = (entrada * .10 - desconto * .09 + saida * .50) / 1_000_000
        registrar(dict(registro, repeticao=repeticao, caso=caso['id'], braco=braco,
                       segundos=monotonic()-inicio, uso=consumo, uso_indefinido=indefinido, custo_usd=custo))
        if indefinido:
            raise RuntimeError('uso_ausente')



def coletar_chat_completions(chave, registrar, *, transporte=None):
    """Entrada da coleta autorizada. Sem CLI que possa ativá-la por engano."""
    with httpx.Client(timeout=MODELO['timeout'], follow_redirects=False, transport=transporte) as http:
        modelo = ChatOpenAI(api_key=chave, http_client=http, http_socket_options=(), **MODELO)
        coletar(modelo, registrar)
