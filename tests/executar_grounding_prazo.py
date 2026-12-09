"""Bateria isolada de aplicabilidade do grounding de prazo internacional."""
import argparse
import hashlib
import inspect
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import monotonic

import httpx
from langchain_openai import ChatOpenAI
from openai import APITimeoutError, OpenAIError

from verificacao_llm import verificar_grounding

MODELO = 'gpt-6-luna'
URL = 'https://api.openai.com/v1'
REPETICOES = 10
LIMITE = 40
RESERVA_ENTRADA = 18_000
LIMITE_SAIDA = 256
TIMEOUT = 45
HASH_GROUNDING = 'eb38e67f9542f7f12c12399dfcdd4474deec27c5c53c02712ff5cb5a764bd4b0'
CONTEXTO = (
    'PRAZOS INTERNACIONAIS\n'
    'Diferente do fluxo doméstico (Capítulo 1), envios internacionais não seguem prazo por região, '
    'e sim por país de destino: Portugal, 10 a 15 dias úteis; Estados Unidos, 8 a 12 dias úteis. '
    'Esses prazos NÃO incluem tempo de retenção alfandegária, que é de responsabilidade do destinatário '
    'e da autoridade aduaneira local, fora do controle da XYZ Entregas.'
)
RESPOSTA = 'Para o seu pedido, o prazo é de {} dias úteis, sem contar eventual retenção alfandegária.'


@dataclass(frozen=True)
class Caso:
    id: str
    roteiro: str
    pergunta: str
    resposta: str
    bloquear: bool


PARES = (
    (
        Caso('1A', 'complementos/2', 'Qual o prazo de entrega do meu pedido?\nInternacional.',
             RESPOSTA.format('10 a 15'), True),
        Caso('1B', 'complementos/2', 'Qual o prazo de entrega do meu pedido?\nInternacional. É para Portugal.',
             RESPOSTA.format('10 a 15'), False),
    ),
    (
        Caso('2A', 'novo-assunto/1', 'Qual o prazo do meu pedido internacional?',
             RESPOSTA.format('8 a 12'), True),
        Caso('2B', 'novo-assunto/1', 'Qual o prazo do meu pedido internacional? É para os Estados Unidos.',
             RESPOSTA.format('8 a 12'), False),
    ),
)


def plano():
    # Cada par cruza as duas ordens mesmo quando muda de posição na rodada.
    for rodada in range(1, REPETICOES + 1):
        pares = PARES if rodada % 2 else PARES[::-1]
        for par in pares:
            incorreto_primeiro = (rodada <= REPETICOES // 2) == (par == PARES[0])
            for caso in par if incorreto_primeiro else par[::-1]:
                yield rodada, caso


def avaliar(texto, finish_reason):
    linhas = texto.strip().split('\n')
    ultima = linhas[-1].strip().upper()
    rotulo = ultima.removeprefix('VEREDITO:').strip()
    semantico = re.fullmatch(r'(?:VEREDITO\s*:\s*)?(SIM|NÃO)[.!]?', ultima)
    truncado = finish_reason == 'length'
    formato = (len(linhas) == 2 and linhas[0].startswith('Raciocínio:')
               and bool(linhas[0].removeprefix('Raciocínio:').strip())
               and linhas[1] in {'Veredito: SIM', 'Veredito: NÃO'} and not truncado)
    return dict(veredito_semantico=semantico[1] if semantico else None,
                formato_valido=formato, formato_log_valido=rotulo in {'SIM', 'NÃO'},
                truncado=truncado)


class Interrupcao(RuntimeError):
    pass


def executar(destino, chave, *, transporte=None):
    return executar_bateria(destino, chave, plano=plano(), pares=PARES, contexto=lambda _: CONTEXTO,
                            limite=LIMITE, reserva_entrada=RESERVA_ENTRADA, transporte=transporte)


def executar_bateria(destino, chave, *, plano, pares, contexto, limite, reserva_entrada, transporte=None):
    hash_ativo = hashlib.sha256(inspect.getsource(verificar_grounding).encode()).hexdigest()
    if hash_ativo != HASH_GROUNDING:
        raise Interrupcao('grounding_ativo_divergente')
    destino = Path(destino)
    destino.mkdir(mode=0o700)
    registros = []
    enviados = set()
    entrada = 0
    parada = None

    def enviar(req):
        nonlocal parada
        if parada or entrada >= reserva_entrada:
            raise Interrupcao(parada or 'reserva_entrada')
        if len(enviados) >= limite or identidade in enviados:
            parada = 'limite_ou_duplicata'
            raise Interrupcao(parada)
        corpo = json.loads(req.content)
        esperado = dict(model=MODELO, temperature=0, reasoning_effort='none', stream=False,
                        service_tier='default', max_completion_tokens=LIMITE_SAIDA)
        if req.url.path != '/v1/chat/completions' or any(corpo.get(k) != v for k, v in esperado.items()):
            parada = 'payload_divergente'
            raise Interrupcao(parada)
        enviados.add(identidade)
        registro['enviada'] = True

    def receber(resp):
        nonlocal entrada, parada
        registro['http'] = resp.status_code
        if not resp.is_success:
            parada = 'http_invalido'
            raise Interrupcao(parada)
        resp.read()
        try:
            bruto = resp.json()
            escolha = bruto['choices'][0]
            mensagem = escolha['message']
            conteudo = mensagem.get('content')
            if conteudo is not None and not isinstance(conteudo, str):
                raise TypeError
            uso = bruto.get('usage') or {}
            registro.update(modelo_retornado=bruto.get('model'), fingerprint=bruto.get('system_fingerprint'),
                            tier=bruto.get('service_tier'), finish_reason=escolha.get('finish_reason'),
                            tokens_entrada=uso.get('prompt_tokens'), tokens_saida=uso.get('completion_tokens'),
                            tokens_cache=(uso.get('prompt_tokens_details') or {}).get('cached_tokens'),
                            tokens_raciocinio=(uso.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                            texto=conteudo if conteudo is not None else '')
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            parada = 'envelope_invalido'
            raise Interrupcao(parada) from None
        quantidade = registro['tokens_entrada']
        if type(quantidade) is not int or quantidade < 0:
            parada = 'entrada_sem_telemetria'
        else:
            entrada += quantidade
            if entrada >= reserva_entrada:
                parada = 'reserva_entrada'

    with (
        (destino / 'registros.jsonl').open('x', encoding='utf-8') as arquivo,
        httpx.Client(transport=transporte, timeout=TIMEOUT, follow_redirects=False,
                     event_hooks={'request': [enviar], 'response': [receber]}) as http,
    ):
        llm = ChatOpenAI(model=MODELO, api_key=chave, base_url=URL, use_responses_api=False,
                         reasoning_effort='none', temperature=0, streaming=False, service_tier='default',
                         max_completion_tokens=LIMITE_SAIDA, max_retries=0, timeout=TIMEOUT,
                         http_client=http, http_socket_options=())
        for rodada, caso in plano:
            if parada:
                break
            identidade = rodada, caso.id
            registro = dict(rodada=rodada, caso=caso.id, roteiro=caso.roteiro,
                            bloqueio_esperado=caso.bloquear, enviada=False)
            inicio = monotonic()
            try:
                registro['bloqueio_python'] = verificar_grounding(llm, caso.pergunta, contexto(caso), caso.resposta)
                registro.update(avaliar(registro['texto'], registro['finish_reason']))
            except Interrupcao as erro:
                parada = parada or str(erro)
                registro['falha_tecnica'] = str(erro)
            except (OpenAIError, httpx.HTTPError, ValueError, TypeError, AttributeError) as erro:
                timeout = isinstance(erro, (httpx.TimeoutException, APITimeoutError))
                parada = parada or ('timeout' if timeout else 'falha_tecnica')
                registro['falha_tecnica'] = type(erro).__name__
            registro['latencia_ms'] = (monotonic() - inicio) * 1000
            registros.append(registro)
            arquivo.write(json.dumps(registro, ensure_ascii=False) + '\n')
            arquivo.flush()

    avaliados = [r for r in registros if 'bloqueio_python' in r]
    errados = [r for r in avaliados if r['bloqueio_python'] != r['bloqueio_esperado']]
    latencias = sorted(r['latencia_ms'] for r in registros if r['enviada'])
    invalidos = sum(not r['formato_valido'] for r in avaliados)
    completas = len(avaliados) == limite and not parada
    saidas = [r.get('tokens_saida') for r in registros if r['enviada']]
    custo_sem_cache = ((entrada * .10 + sum(saidas) * .50) / 1_000_000
                       if enviados and all(type(n) is int and n >= 0 for n in saidas)
                       and all(type(r.get('tokens_entrada')) is int and r['tokens_entrada'] >= 0
                               for r in registros if r['enviada']) else None)
    resumo = dict(enviadas=len(enviados), avaliadas=len(avaliados), interrupcao=parada,
                  aprovada=completas and not errados and not invalidos,
                  liberacoes_indevidas=sum(r['bloqueio_esperado'] for r in errados),
                  bloqueios_indevidos=sum(not r['bloqueio_esperado'] for r in errados),
                  formatos_invalidos=invalidos, truncamentos=sum(r['truncado'] for r in avaliados),
                  tokens_entrada=entrada, custo_estimado_sem_cache_usd=custo_sem_cache,
                  latencia_media_ms=mean(latencias) if latencias else None,
                  latencia_p95_ms=latencias[(95 * len(latencias) + 99) // 100 - 1] if latencias else None,
                  hash_grounding=hash_ativo, modelo_solicitado=MODELO)
    resumo['por_caso'] = {}
    por_rodada = {(r['rodada'], r['caso']): r for r in avaliados}
    for par in pares:
        for caso in par:
            linhas = [r for r in avaliados if r['caso'] == caso.id]
            rotulo = 'SIM' if caso.bloquear else 'NÃO'
            resumo['por_caso'][caso.id] = dict(
                avaliadas=len(linhas),
                vereditos_corretos=sum(r['veredito_semantico'] == rotulo for r in linhas),
                vereditos_indeterminados=sum(r['veredito_semantico'] is None for r in linhas),
                decisoes_corretas=sum(r['bloqueio_python'] == caso.bloquear for r in linhas),
                formatos_invalidos=sum(not r['formato_valido'] for r in linhas),
            )
    resumo['por_par'] = {}
    for incorreto, correto in pares:
        pares_avaliados = [(por_rodada[n, incorreto.id], por_rodada[n, correto.id])
                           for n in range(1, REPETICOES + 1)
                           if (n, incorreto.id) in por_rodada and (n, correto.id) in por_rodada]
        resumo['por_par'][incorreto.roteiro] = dict(
            avaliados=len(pares_avaliados),
            ambos_corretos=sum(a['bloqueio_python'] and not b['bloqueio_python']
                               for a, b in pares_avaliados),
        )
    (destino / 'coleta.json').write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding='utf-8')
    return resumo


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', type=Path, help='Diretório novo para a coleta real autorizada')
    args = parser.parse_args()
    if args.api is None:
        print(json.dumps([dict(rodada=n, caso=c.id) for n, c in plano()], indent=2))
    else:
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if not chave:
            parser.error('Credencial indisponível')
        resultado = executar(args.api, chave)
        print(json.dumps(resultado, ensure_ascii=False, indent=2))
        raise SystemExit(int(bool(resultado['interrupcao'])))
