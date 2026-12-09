"""Coleta autorizada do experimento A. Não usa o holdout nem o pipeline."""
import argparse
import hashlib
import json
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic

from preparar_experimento_suficiencia import BracoPromptV1, FIXTURES, carregar

ROOT = FIXTURES.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
MODELO = 'gpt-4o-mini-2024-07-18'


def executar(destino, chave):
    import httpx
    from langchain_core.exceptions import OutputParserException
    from langchain_openai import ChatOpenAI
    from openai import APIError
    from pydantic import ValidationError
    from verificacao_llm import verificar_informacao_suficiente

    casos = carregar('A')
    assert len(casos) == 20 and sum(len(c['turnos']) for c in casos) == 24
    arquivos = (
        ROOT / 'src/verificacao_llm.py', FIXTURES / 'prompt_suficiencia_v1.txt',
        FIXTURES / 'regressao_suficiencia_v2.json',
        ROOT / 'tests/casos_suficiencia.v2.proposta.md',
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in arquivos}
    logging.getLogger('max').disabled = True
    logging.getLogger('max.verificadores').disabled = True
    trava = Lock()
    with destino.open('x', encoding='utf-8') as saida:
        def repeticao(numero):
            atual = {}

            def enviar(request):
                if atual.get('chamadas'):
                    raise RuntimeError('Tentativa adicional bloqueada antes do envio')
                atual['chamadas'] = 1

            def receber(response):
                atual['status'] = response.status_code
                if response.is_success:
                    response.read()
                    bruto = response.json()
                    uso = bruto.get('usage') or {}
                    atual['tokens_entrada'] = uso.get('prompt_tokens')
                    atual['tokens_saida'] = uso.get('completion_tokens')
                    atual['modelo'] = bruto.get('model')
                    atual['fingerprint'] = bruto.get('system_fingerprint')
                    atual['motivo_termino'] = next(
                        (item.get('finish_reason') for item in bruto.get('choices', [])), None
                    )

            with httpx.Client(timeout=45, follow_redirects=False, event_hooks={
                'request': [enviar], 'response': [receber],
            }) as http:
                modelo = ChatOpenAI(
                    model=MODELO, temperature=0, max_retries=0, api_key=chave,
                    base_url='https://api.openai.com/v1', http_client=http, http_socket_options=(),
                )
                bracos = {'v1': BracoPromptV1(modelo), 'v2': modelo}
                for caso in casos:
                    for indice, turno in enumerate(caso['turnos'], 1):
                        ordem = ('v1', 'v2') if numero % 2 else ('v2', 'v1')
                        for braco in ordem:
                            atual = {
                                'conjunto': 'A', 'braco': braco, 'repeticao': numero,
                                'caso': caso['id'], 'categoria': caso['categoria'], 'turno': indice,
                                'consulta_geral': turno['consulta_geral'],
                                'continuidade_aplicavel': bool(turno['pendencia']), 'chamadas': 0,
                            }
                            inicio = monotonic()
                            try:
                                resposta = verificar_informacao_suficiente(
                                    bracos[braco], turno['pergunta'], tuple(turno['pendencia'])
                                )
                            except (APIError, httpx.HTTPError) as erro:
                                atual.update(resultado='api', erro=type(erro).__name__)
                            except (ValidationError, OutputParserException, ValueError) as erro:
                                atual.update(resultado='estrutural', erro=type(erro).__name__)
                                if isinstance(erro, ValidationError):
                                    regras = {
                                        'dados_faltantes contém categorias repetidas': 'duplicatas',
                                        'Informação suficiente exige lista vazia e mensagem nula': 'suficiente_com_dados_ou_mensagem',
                                        'Informação insuficiente exige dados e uma mensagem de esclarecimento': 'insuficiente_sem_dados_ou_mensagem',
                                        'OUTRO exige descrição': 'outro_sem_descricao',
                                        'A descrição só se aplica a OUTRO': 'descricao_sem_outro',
                                    }
                                    atual['validacao'] = [
                                        {'tipo': item['type'], 'campo': list(item['loc']),
                                         'regra': regras.get(str(item.get('ctx', {}).get('error')))}
                                        for item in erro.errors(include_input=False)
                                    ]
                                elif str(erro) == 'O modelo não retornou a verificação estruturada':
                                    atual['regra'] = 'resultado_ausente'
                                elif str(erro) == 'O indicador de continuidade deve ser preenchido somente com pendência':
                                    atual['regra'] = 'continuidade_nula_ou_indevidamente_preenchida'
                            else:
                                # Somente entradas sintéticas. Não persistir respostas rejeitadas,
                                # cabeçalhos, mensagens de erro do provedor ou credenciais.
                                atual.update(resultado='valida', saida=resposta.model_dump(mode='json'))
                            atual['latencia_ms'] = (monotonic() - inicio) * 1000
                            atual['artefatos_sha256'] = hashes
                            with trava:
                                saida.write(json.dumps(atual, ensure_ascii=False) + '\n')
                                saida.flush()
            print(f'Repetição pareada {numero} registrada', flush=True)

        with ThreadPoolExecutor(max_workers=4) as executor:
            list(executor.map(repeticao, range(1, 11)))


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
