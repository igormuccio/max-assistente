"""Coleta isolada conforme o protocolo registrado em docs/arquivo/experimentos-assistidos-codex.md."""
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import SystemRandom
from threading import Lock
from time import monotonic

import httpx
from langchain_openai import ChatOpenAI
from langchain_core.exceptions import OutputParserException
from openai import OpenAIError
from pydantic import ValidationError

from executar_experimento_v3 import (ROOT, Interrupcao, custo_standard, diagnosticar, observar,
                                     plano, sha256)
from executar_experimento_v4 import _pontuacao, _projetar, manifesto
from variantes_v2_pontuais import carregar

ENSAIOS = {
    'postagem': (20, 216000, (
        ('v3-postagem-marco', 1), ('outro-postagem-positiva', 1), ('atraso-postagem-controle', 1),
        ('atraso-com-dados', 1), ('v3-orientacao-postagem', 1), ('v3-acao-extravio-sem-confirmacao', 1),
    )),
    'prazo': (30, 486000, (
        ('complementos', 2), ('novo-assunto', 1), ('complementos', 1), ('complementos', 3),
        ('prazo-exterior', 1), ('prazo-domestico', 1), ('origem-nao-e-destino', 1),
        ('extravio-internacional', 1), ('v3-orientacao-extravio', 1),
    )),
}
DESTINO = ROOT / 'logs/application/experimentos_v2_pontuais'


def artefatos():
    hashes = manifesto()
    for p in (Path(__file__), Path(__file__).with_name('variantes_v2_pontuais.py')):
        hashes[str(p.relative_to(ROOT))] = sha256(p)
    return hashes


def executar(destino, chave, transporte=None):
    hashes = artefatos()
    matriz = {k: (bloco, *t) for bloco, grupos in plano().items() for _, k, t, _, _ in grupos[0]}
    limite_total = sum(2 * n * len(casos) for n, _, casos in ENSAIOS.values())
    assert limite_total == 780
    total = 0
    destino.mkdir(mode=0o700)
    fichas = []
    for variante, (repeticoes, reserva, casos) in ENSAIOS.items():
        pasta = destino / variante
        pasta.mkdir(mode=0o700)
        modulos = {b: carregar(b) for b in ('v2', variante)}
        limite = 2 * repeticoes * len(casos)
        trava = Lock()
        enviados = set()
        entrada = 0
        parada = None

        def par(item):
            nonlocal entrada, parada, total
            rep, posicao_caso, (caso, indice) = item
            bloco, turno, categoria = matriz[caso, indice]
            ordem = ('v2', variante) if (rep + posicao_caso) % 2 else (variante, 'v2')
            r = {}

            def enviar(req):
                nonlocal parada, total
                with trava:
                    if parada:
                        raise Interrupcao('envio_bloqueado')
                    if entrada >= reserva:
                        parada = 'reserva_entrada'
                        raise Interrupcao(parada)
                    id_envio = (rep, caso, indice, r['braco'])
                    if id_envio in enviados or len(enviados) >= limite or total >= limite_total:
                        parada = 'limite_ou_duplicata'
                        raise Interrupcao(parada)
                    corpo = json.loads(req.content)
                    ferramenta, = corpo['tools']
                    funcao = ferramenta['function']
                    if (req.url.path != '/v1/chat/completions' or corpo.get('model') != 'gpt-6-luna'
                            or corpo.get('reasoning_effort') != 'none' or corpo.get('temperature') != 0
                            or corpo.get('max_completion_tokens') != 1024 or corpo.get('service_tier') != 'default'
                            or corpo.get('stream') is not False or funcao.get('strict') is not True
                            or set(funcao['parameters']['required']) != set(schema.model_fields)
                            or funcao['name'] != schema.__name__):
                        parada = 'payload_divergente'
                        raise Interrupcao(parada)
                    enviados.add(id_envio)
                    total += 1
                    r['chamadas'] = 1

            def receber(resp):
                nonlocal entrada, parada
                r['status'] = resp.status_code
                if not resp.is_success:
                    with trava:
                        parada = parada or 'falha_tecnica'
                    return
                resp.read()
                try:
                    bruto = resp.json()
                    escolhas = bruto['choices']
                    if not isinstance(escolhas, list) or not all(isinstance(x, dict) for x in escolhas):
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    with trava:
                        parada = parada or 'envelope_invalido'
                    raise Interrupcao('envelope_invalido') from None
                uso = bruto.get('usage') or {}
                r.update(modelo=bruto.get('model'), fingerprint=bruto.get('system_fingerprint'),
                         tier=bruto.get('service_tier'), tokens_entrada=uso.get('prompt_tokens'),
                         tokens_saida=uso.get('completion_tokens'),
                         tokens_cache=(uso.get('prompt_tokens_details') or {}).get('cached_tokens'),
                         tokens_raciocinio=(uso.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                         finish_reason=escolhas[0].get('finish_reason') if escolhas else None,
                         projecao=observar(bruto, schema.__name__))
                with trava:
                    quantidade = r['tokens_entrada']
                    if type(quantidade) is int and quantidade >= 0:
                        entrada += quantidade
                        if entrada >= reserva:
                            parada = parada or 'reserva_entrada'
                    else:
                        parada = parada or 'entrada_sem_telemetria'

            with httpx.Client(transport=transporte, timeout=45, follow_redirects=False,
                              event_hooks={'request': [enviar], 'response': [receber]}) as http:
                llm = ChatOpenAI(model='gpt-6-luna', api_key=chave, base_url='https://api.openai.com/v1',
                                 use_responses_api=False, reasoning_effort='none', temperature=0,
                                 max_completion_tokens=1024, service_tier='default', timeout=45,
                                 max_retries=0, http_client=http, http_socket_options=())
                for pos, braco in enumerate(ordem, 1):
                    with trava:
                        if parada:
                            return
                    modulo = modulos[braco]
                    pendencia = tuple(turno['pendencia'])
                    schema = modulo._VerificacaoComPendencia if pendencia else modulo._VerificacaoSemPendencia
                    r = dict(bloco=bloco, repeticao=rep, caso=caso, turno=indice, braco=braco, ordem=ordem,
                             posicao=pos, categoria=categoria, consulta_geral=turno['consulta_geral'],
                             continuidade_aplicavel=bool(pendencia), chamadas=0,
                             requisitos_determinantes_ausentes=turno.get('requisitos_determinantes_ausentes', False))
                    inicio = monotonic()
                    try:
                        saida = modulo.verificar_informacao_suficiente(llm, turno['pergunta'], pendencia)
                    except (OpenAIError, httpx.HTTPError, Interrupcao) as erro:
                        with trava:
                            parada = parada or 'falha_tecnica'
                        if not r['chamadas']:
                            return
                        r.update(resultado='api', codigo=type(erro).__name__)
                    except (ValidationError, OutputParserException, ValueError) as erro:
                        r.update(resultado='estrutural', diagnostico=diagnosticar(erro, r.get('projecao', {})))
                    else:
                        r.update(resultado='valida', saida=saida.model_dump(mode='json'))
                    if r.get('finish_reason') == 'length':
                        r.pop('saida', None)
                        r.update(resultado='estrutural', diagnostico={'codigo': 'truncamento_limite_saida'})
                    r['latencia_ms'] = (monotonic() - inicio) * 1000
                    r['custo_standard_usd'] = custo_standard(
                        r.get('tokens_entrada'), r.get('tokens_saida'), r.get('tokens_cache'))
                    base = dict(r, braco='v2') if variante == 'prazo' and braco != 'v2' else r
                    ficha = _pontuacao(base, turno)
                    if base is not r:
                        for campo in ('v3_comum', 'adjudicacao_id', 'adjudicacao_base'):
                            if campo in base:
                                r[campo] = base[campo]
                    if 'saida' in r:
                        if 'tempo_desde_pedido' in r['saida']['dados_faltantes']:
                            proj = r.get('projecao', {}).get('campos')
                            if proj is not None:
                                proj['dados_faltantes'] = _projetar(r['saida'])['dados_faltantes']
                        r['saida'] = _projetar(r['saida'])
                    with trava:
                        if ficha:
                            fichas.append(ficha)
                        arquivo.write(json.dumps(r, ensure_ascii=False) + '\n')
                        arquivo.flush()

        itens = [(rep, p, caso) for rep in range(1, repeticoes + 1) for p, caso in enumerate(casos)]
        with (pasta / 'registros.jsonl').open('x', encoding='utf-8') as arquivo:
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(par, itens))
        meta = dict(artefatos=hashes, hash_registros=sha256(pasta / 'registros.jsonl'),
                    requisicoes=len(enviados), limite=limite, tokens_entrada=entrada, reserva=reserva,
                    interrupcao=parada)
        (pasta / 'coleta.json').write_text(json.dumps(meta, indent=2))
        print(variante, {k: v for k, v in meta.items() if k != 'artefatos'}, flush=True)
        if parada:
            break

    SystemRandom().shuffle(fichas)
    if len({f['id'] for f in fichas}) != len(fichas):
        raise ValueError('IDs cegos duplicados')
    for nome, conteudo in (('fichas_cegas.json', fichas),
                            ('pareceres.modelo.json', {f['id']: [] for f in fichas})):
        (destino / nome).write_text(json.dumps(conteudo, ensure_ascii=False, indent=2), encoding='utf-8')
    (destino / 'hashes_adjudicacao.json').write_text(json.dumps(
        {nome: sha256(destino / nome) for nome in ('fichas_cegas.json', 'pareceres.modelo.json')}, indent=2))


if __name__ == '__main__':
    executar(DESTINO, os.environ['MAX_OPENAI_API_KEY'])
