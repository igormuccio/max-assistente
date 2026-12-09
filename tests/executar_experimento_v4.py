"""Coleta V2/V4. O executor anterior é congelado pelo manifesto da coleta original."""
import argparse
import importlib.util
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import ValidationError

from executar_experimento_v3 import (
    ROOT, ARQUIVO_V2, ETAPAS, LIMITES, PONTOS, RESERVA_ENTRADA, TEMPO, TETO_SAIDA,
    Interrupcao, consenso, custo_standard, diagnosticar, ficha, ler_linhas,
    manifesto as manifesto_v3, observar, plano as plano_v3, projetar, resumir, sha256,
    _pontuacao as pontuacao_legada,
)
import rubrica_suficiencia_v3 as rubrica_v3
import verificador_experimental_v4 as variante_v4

BRACOS = ('v2', 'v4')
HISTORICO = ROOT / 'logs/application/experimento_v2_v3'
HASHES_HISTORICOS = {
    'coleta.json': '292c74171e1657dca4bfa57822d38edb8e5319d07585808bccb6602d9faaab09',
    'registros.jsonl': '3a5f9c2439fab571dc124ea6958a4357f94cdd3f6978610d29be35f0d9fffa9c',
    'fichas_cegas.json': '5ef8444b34c2af765ce802760eb47c7a7b38194c987353e0f5eec208f7cf4491',
    'pareceres_consolidados.json': 'cb036e4cf9d998b44f498d194d9ed2775d1ee0f0824c8fb5b341885a1a716453',
    'relatorio_definitivo.json': '89ddeabfd6c2256aa6021ab7dd47eb6b5cf7f8ef2ff65188996d4e95a4a4ae39',
}


def manifesto():
    for nome, esperado in HASHES_HISTORICOS.items():
        if sha256(HISTORICO / nome) != esperado:
            raise ValueError(f'Artefato histórico divergente: {nome}')
    artefatos = manifesto_v3()
    if json.loads((HISTORICO / 'coleta.json').read_text())['artefatos'] != artefatos:
        raise ValueError('O manifesto da coleta V2/V3 divergiu')
    for path in (Path(__file__), Path(variante_v4.__file__), variante_v4.PROMPT):
        artefatos[str(path.relative_to(ROOT))] = sha256(path)
    artefatos.update({str((HISTORICO / nome).relative_to(ROOT)): valor
                      for nome, valor in HASHES_HISTORICOS.items()})
    return artefatos


def plano():
    return {bloco: [[(*par[:-1], tuple('v4' if v == 'v3' else v for v in par[-1])) for par in grupo]
                    for grupo in grupos] for bloco, grupos in plano_v3().items()}


def _projetar(saida):
    publicavel = projetar(saida)
    if 'dados_faltantes' in saida:
        # A saída já foi validada pelo contrato próprio do braço.
        publicavel['dados_faltantes'] = list(saida['dados_faltantes'])
    return publicavel


def _pontuacao(registro, turno):
    if registro['braco'] == 'v2':
        item = pontuacao_legada(registro, turno, None)
        for k in ('criterio_v2', 'decisao_por_gabarito', 'mesma_expectativa_rubrica'):
            registro.pop(k, None)
        return item
    avaliado = dict(registro)
    rubrica_v3.revisar(avaliado, turno)
    registro['v3_comum'] = {k: avaliado[k] for k in PONTOS if k in avaliado}
    if avaliado.get('revisao_textual_pendente'):
        id_cego = uuid4().hex
        registro['adjudicacao_id'] = id_cego
        saida = registro['saida']
        registro['adjudicacao_base'] = {
            'saida': {k: saida[k] for k in ('dados_faltantes', 'informacao_suficiente', 'continua_assunto_anterior')},
            'descricao_coerente': avaliado['descricao_coerente'],
        }
        return ficha(id_cego, turno, saida['mensagem_esclarecimento'])
    return None


def executar(destino, chave, *, transporte=None, base_url='https://api.openai.com/v1',
             reserva_entrada=RESERVA_ENTRADA):
    hashes = manifesto()
    grupos = plano()
    spec = importlib.util.spec_from_file_location('verificador_historico_v2', ARQUIVO_V2)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    versoes = {'v2': v2.verificar_informacao_suficiente, 'v4': variante_v4.verificar}
    trava = Lock()
    chaves = set()
    contagem = Counter()
    entrada = 0
    parada = None
    fichas = []
    destino.mkdir(mode=0o700)
    with (destino / 'registros.jsonl').open('x', encoding='utf-8') as arquivo:
        def repeticao(bloco, pares):
            nonlocal entrada, parada
            r = {}

            def enviar(req):
                nonlocal parada
                with trava:
                    if parada is not None:
                        raise Interrupcao('envio_bloqueado')
                    if entrada >= reserva_entrada:
                        parada = 'reserva_entrada'
                        raise Interrupcao('reserva_entrada')
                    id_envio = tuple(r[k] for k in ('bloco', 'repeticao', 'caso', 'turno', 'braco'))
                    if r['chamadas'] or id_envio in chaves or contagem[bloco] >= LIMITES[bloco] or len(chaves) >= 600:
                        parada = 'limite_ou_duplicata'
                        raise Interrupcao('limite_ou_duplicata')
                    corpo = json.loads(req.content)
                    ferramenta, = corpo['tools']
                    funcao = ferramenta['function']
                    campos = set(funcao['parameters']['required'])
                    enum = funcao['parameters']['properties']['dados_faltantes']['items']['enum']
                    if (req.url.path != '/v1/chat/completions' or corpo.get('model') != 'gpt-6-luna'
                            or corpo.get('temperature') != 0 or corpo.get('reasoning_effort') != 'none'
                            or corpo.get('service_tier') != 'default' or corpo.get('max_completion_tokens') != TETO_SAIDA
                            or corpo.get('stream') is not False or funcao.get('strict') is not True
                            or ('continua_assunto_anterior' in campos) != r['continuidade_aplicavel']
                            or len(campos) != (5 if r['continuidade_aplicavel'] else 4)
                            or ('tempo_desde_pedido' in enum) != (r['braco'] == 'v2')
                            or ('confirmacao_postagem' in enum) != (r['braco'] == 'v4')):
                        parada = 'payload_divergente'
                        raise Interrupcao('payload_divergente')
                    chaves.add(id_envio)
                    contagem[bloco] += 1
                    r['chamadas'] = 1
                    r['ferramenta'] = funcao['name']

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
                    if not isinstance(escolhas, list):
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    with trava:
                        parada = parada or 'envelope_invalido'
                    raise Interrupcao('envelope_invalido') from None
                uso = bruto.get('usage') or {}
                r.update(modelo=bruto.get('model'), fingerprint=bruto.get('system_fingerprint'),
                         tier=bruto.get('service_tier'),
                         tokens_entrada=uso.get('prompt_tokens'), tokens_saida=uso.get('completion_tokens'),
                         tokens_cache=(uso.get('prompt_tokens_details') or {}).get('cached_tokens'),
                         tokens_raciocinio=(uso.get('completion_tokens_details') or {}).get('reasoning_tokens'),
                         finish_reason=escolhas[0].get('finish_reason') if escolhas else None,
                         projecao=observar(bruto, r['ferramenta']))
                with trava:
                    quantidade = r['tokens_entrada']
                    if type(quantidade) is int and quantidade >= 0:
                        entrada += quantidade
                        if entrada >= reserva_entrada:
                            parada = parada or 'reserva_entrada'
                    else:
                        parada = parada or 'entrada_sem_telemetria'

            with httpx.Client(transport=transporte, timeout=TEMPO, follow_redirects=False,
                              event_hooks={'request': [enviar], 'response': [receber]}) as http:
                llm = ChatOpenAI(model='gpt-6-luna', api_key=chave, base_url=base_url,
                                 use_responses_api=False, reasoning_effort='none', temperature=0,
                                 max_completion_tokens=TETO_SAIDA, service_tier='default',
                                 timeout=TEMPO, max_retries=0, http_client=http, http_socket_options=())
                for numero, (caso, indice), (turno, categoria), anterior, ordem in pares:
                    for pos, braco in enumerate(ordem, 1):
                        with trava:
                            if parada is not None:
                                return
                        r = dict(bloco=bloco, repeticao=numero, caso=caso, turno=indice, braco=braco,
                                 categoria=categoria, consulta_geral=turno['consulta_geral'],
                                 continuidade_aplicavel=bool(turno['pendencia']), chamadas=0,
                                 ordem=list(ordem), posicao=pos,
                                 requisitos_determinantes_ausentes=turno.get(
                                     'requisitos_determinantes_ausentes', False))
                        inicio = monotonic()
                        try:
                            saida = versoes[braco](
                                llm, turno['pergunta'], tuple(turno['pendencia']))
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
                        if r['resultado'] != 'api' and r.get('finish_reason') == 'length':
                            r.pop('saida', None)
                            r.update(resultado='estrutural', diagnostico={
                                'etapa': 'resposta', 'codigo': 'truncamento_limite_saida', 'regra': 'resposta_completa'})
                        if r['braco'] == 'v2' and 'saida' in r and 'tempo_desde_pedido' in r['saida']['dados_faltantes']:
                            campos_projetados = r.get('projecao', {}).get('campos')
                            if campos_projetados is not None:
                                campos_projetados['dados_faltantes'] = _projetar(r['saida'])['dados_faltantes']
                        r['latencia_ms'] = (monotonic() - inicio) * 1000
                        r['custo_standard_usd'] = custo_standard(
                            r.get('tokens_entrada'), r.get('tokens_saida'), r.get('tokens_cache'))
                        item = _pontuacao(r, turno)
                        if 'saida' in r:
                            r['saida'] = _projetar(r['saida'])
                        with trava:
                            if item:
                                fichas.append(item)
                            arquivo.write(json.dumps(r, ensure_ascii=False) + '\n')
                            arquivo.flush()

        for bloco in ETAPAS:
            if parada is not None:
                break
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda pares: repeticao(bloco, pares), grupos[bloco]))

    random.SystemRandom().shuffle(fichas)
    fila = destino / 'fichas_cegas.json'
    fila.write_text(json.dumps(fichas, ensure_ascii=False, indent=2), encoding='utf-8')
    meta = {'artefatos': hashes, 'hash_fichas': sha256(fila), 'hash_registros': sha256(destino / 'registros.jsonl'),
            'requisicoes': dict(contagem), 'tokens_entrada_reportados': entrada, 'interrupcao': parada}
    (destino / 'coleta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def relatorio(destino, pareceres=None):
    meta = json.loads((destino / 'coleta.json').read_text())
    fila = destino / 'fichas_cegas.json'
    registros = destino / 'registros.jsonl'
    if (meta['artefatos'] != manifesto() or meta['hash_fichas'] != sha256(fila)
            or meta['hash_registros'] != sha256(registros)):
        raise ValueError('A coleta ou os critérios congelados divergiram')
    if meta['interrupcao'] or meta['requisicoes'] != LIMITES:
        raise ValueError('Coleta incompleta. Preservar registros parciais')
    linhas = ler_linhas(registros)
    grupos = plano()
    esperadas = {}
    for bloco in ETAPAS:
        for repeticao in grupos[bloco]:
            for numero, chave, (turno, _), _, ordem in repeticao:
                for pos, braco in enumerate(ordem, 1):
                    esperadas[(bloco, numero, *chave, braco)] = (pos, turno)
    chaves = [(r['bloco'], r['repeticao'], r['caso'], r['turno'], r['braco']) for r in linhas]
    if len(chaves) != len(esperadas) or set(chaves) != esperadas.keys():
        raise ValueError('Cobertura divergente')
    ids = {f['id'] for f in json.loads(fila.read_text())}
    if ids != {r['adjudicacao_id'] for r in linhas if 'adjudicacao_id' in r} or set(pareceres or {}) != ids:
        raise ValueError('Pareceres cegos incompletos ou desconhecidos')
    for chave, r in zip(chaves, linhas):
        posicao, turno = esperadas[chave]
        if posicao != r['posicao'] or r['chamadas'] != 1 or r['resultado'] == 'api':
            raise ValueError('Ordem, envio ou resultado inválido')
        if 'adjudicacao_id' in r:
            base = r['adjudicacao_base']
            revisao = dict(r, saida=dict(base['saida'], mensagem_esclarecimento=None, descricao_outro=None))
            rubrica_v3.revisar(revisao, turno, parecer=consenso(pareceres[r['adjudicacao_id']]),
                               descricao_validada=base['descricao_coerente'])
            r['v3_comum'] = {k: revisao[k] for k in PONTOS if k in revisao}

    rel = {}
    for bloco in ETAPAS:
        rel[bloco] = {}
        for braco in BRACOS:
            rr = [r for r in linhas if r['bloco'] == bloco and r['braco'] == braco]
            pontuadas = [dict(r, **r['v3_comum'])
                         for r in rr]
            resumo = resumir(pontuadas)
            for nome, decisao in (('falsos_positivos', True), ('falsos_negativos', False)):
                resumo[nome] = sum(r['resultado'] == 'valida' and not r['suficiencia_correta']
                                    and r['saida']['informacao_suficiente'] is decisao
                                    for r in pontuadas)
            custos = [r['custo_standard_usd'] for r in rr if r['custo_standard_usd'] is not None]
            resumo['custo_estimado_usd'] = sum(custos) if custos else None
            resumo['custo_por_classificacao_medida_usd'] = sum(custos) / len(custos) if custos else None
            resumo['custo_por_contrato_correto_usd'] = sum(custos) / resumo['contrato']['n'] if (
                len(custos) == len(rr) and resumo['contrato']['n']) else None
            resumo['turnos_com_custo'] = len(custos)
            for campo in ('tokens_cache', 'tokens_raciocinio'):
                valores = [r[campo] for r in rr if r.get(campo) is not None]
                resumo[campo] = sum(valores) if valores else None
                resumo[campo + '_observacoes'] = len(valores)
            metas = {'suficiencia': .95, 'contrato': .90, 'invalida': 0, 'repetiu_dado': 0}
            if bloco == 'regressao':
                metas.update(continuidade=.95, geral_bloqueada=0)
            resumo['criterios'] = {
                k: resumo[k]['taxa'] is not None and
                (resumo[k]['taxa'] >= alvo if alvo else resumo[k]['taxa'] == 0) for k, alvo in metas.items()
            }
            if bloco == 'regressao':
                for g in ('por_categoria', 'por_repeticao'):
                    resumo['criterios'][g] = {k: v['suficiencia']['taxa'] >= .90 for k, v in resumo[g].items()}
            else:
                pendentes = [r for r in rr if r['requisitos_determinantes_ausentes']]
                indevidas = sum(r.get('saida', {}).get('informacao_suficiente') is True for r in pendentes)
                resumo['liberacao_indevida'] = {'n': indevidas, 'total': len(pendentes)}
                resumo['criterios']['liberacao_indevida'] = indevidas == 0
            falhas = [r for r in pontuadas if not r.get('contrato_correto', False)]
            resumo['falhas_por_roteiro_turno'] = dict(Counter(
                f'{r["caso"]}/{r["turno"]}/{r.get("tipo_falha")}/{r.get("gravidade")}' for r in falhas))
            resumo['postagem_em_falhas_de_contrato'] = dict(Counter(
                f'{r["caso"]}/{r["turno"]}' for r in falhas
                if 'confirmacao_postagem' in r.get('saida', {}).get('dados_faltantes', [])))
            resumo['pedidos_redundantes_por_roteiro_turno'] = dict(Counter(
                f'{r["caso"]}/{r["turno"]}' for r in pontuadas if r.get('dado_repetido', False)))
            rel[bloco][braco] = resumo
    rel['implementacao_mesmo_gabarito_v3'] = {}
    for bloco in ETAPAS:
        pares = {(r['repeticao'], r['caso'], r['turno'], r['braco']): r
                 for r in linhas if r['bloco'] == bloco}
        rel['implementacao_mesmo_gabarito_v3'][bloco] = {
            campo: dict(Counter(
                f'{int(bool(v["v3_comum"].get(campo)))}-{int(bool(pares[(*k[:3], "v4")]["v3_comum"].get(campo)))}'
                for k, v in pares.items() if k[-1] == 'v2'))
            for campo in ('suficiencia_correta', 'contrato_correto')
        }
    referencia = json.loads((HISTORICO / 'relatorio_definitivo.json').read_text())
    rel['referencia_secundaria_historica_v3'] = {
        bloco: referencia[bloco]['v3'] for bloco in ETAPAS
    }
    return rel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--api', type=Path, help='Diretório novo. Somente após autorização explícita.')
    modo.add_argument('--resumir', type=Path)
    parser.add_argument('--pareceres', type=Path)
    args = parser.parse_args()
    if args.api:
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if not chave:
            parser.error('Credencial indisponível')
        resultado = executar(args.api, chave)
        print(json.dumps(resultado, ensure_ascii=False))
        return int(bool(resultado['interrupcao']))
    if args.resumir:
        pareceres = json.loads(args.pareceres.read_text()) if args.pareceres else None
        print(json.dumps(relatorio(args.resumir, pareceres), ensure_ascii=False, indent=2))
    else:
        plano()
        print(json.dumps({'limites': LIMITES, 'reserva_entrada': RESERVA_ENTRADA,
                          'teto_saida': TETO_SAIDA, 'artefatos': manifesto()}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
