"""Coleta autorizada e limitada do Experimento C de suficiência."""
import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic, time

from preparar_experimento_b import REPETICOES
from preparar_experimento_c import FIXTURES, SNAPSHOT, classificar, plano


def executar(destino, chave):
    import httpx
    from langchain_core.exceptions import OutputParserException
    from langchain_openai import ChatOpenAI
    from openai import APIError
    from pydantic import ValidationError

    itens = list(plano())
    assert len(itens) == 600
    assert Counter(l['braco'] for l in itens) == {'minimo': 200, 'intermediario': 200, 'completo': 200}
    artefatos = [FIXTURES / 'experimento_b_politicas.txt',
                 FIXTURES / 'regressao_suficiencia_v2.json',
                 FIXTURES / 'experimento_c_prompts_schemas.md',
                 Path(__file__).with_name('preparar_experimento_b.py'),
                 Path(__file__).with_name('preparar_experimento_c.py'),
                 Path(__file__).resolve(), FIXTURES.parents[1] / 'src/verificacao_llm.py']
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in artefatos}
    trava = Lock()
    enviadas = 0
    with destino.open('x', encoding='utf-8') as arquivo:
        def repeticao(numero):
            atual = {}

            def enviar(request):
                nonlocal enviadas
                with trava:
                    if atual['chamadas'] or enviadas >= len(itens):
                        raise RuntimeError('Limite de requisições atingido')
                    atual['chamadas'] = 1
                    enviadas += 1

            def receber(response):
                atual['status'] = response.status_code
                if response.is_success:
                    response.read()
                    bruto = response.json()
                    uso = bruto.get('usage') or {}
                    atual.update(tokens_entrada=uso.get('prompt_tokens'),
                                 tokens_saida=uso.get('completion_tokens'),
                                 snapshot=bruto.get('model'),
                                 fingerprint=bruto.get('system_fingerprint'))
                    escolha = next(iter(bruto.get('choices', [])), {})
                    atual['motivo_termino'] = escolha.get('finish_reason')

            with httpx.Client(timeout=45, follow_redirects=False, event_hooks={
                'request': [enviar], 'response': [receber],
            }) as http:
                modelo = ChatOpenAI(
                    model=SNAPSHOT, temperature=0, max_retries=0, api_key=chave,
                    base_url='https://api.openai.com/v1', http_client=http, http_socket_options=(),
                )
                for indice, item in enumerate(itens):
                    if item['repeticao'] != numero:
                        continue
                    atual = {k: v for k, v in item.items() if k != 'entrada'}
                    atual.update(chamadas=0, artefatos_sha256=hashes,
                                 posicao_trio=indice % 3 + 1, inicio_epoch=time())
                    inicio = monotonic()
                    try:
                        resposta = classificar(item['braco'], modelo, item['entrada'])
                        atual.update({k: v for k, v in resposta.items() if v is not None or k == 'decisao'})
                    except (APIError, httpx.HTTPError) as erro:
                        atual.update(resultado='api', decisao=None, erro=type(erro).__name__)
                    except (OutputParserException, ValidationError, ValueError) as erro:
                        atual.update(resultado='invalida', decisao=None, erro=type(erro).__name__)
                    atual['latencia_ms'] = (monotonic() - inicio) * 1000
                    with trava:
                        arquivo.write(json.dumps(atual, ensure_ascii=False) + '\n')
                        arquivo.flush()
            print(f'Repetição pareada {numero} registrada', flush=True)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(repeticao, range(1, REPETICOES + 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', action='store_true')
    parser.add_argument('--relatorio', type=Path, required=True)
    args = parser.parse_args()
    if not args.api:
        parser.error('A execução exige --api e autorização explícita')
    chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
    if not chave:
        parser.error('Credencial indisponível')
    args.relatorio.parent.mkdir(parents=True, exist_ok=True)
    executar(args.relatorio, chave)


if __name__ == '__main__':
    main()
