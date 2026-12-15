"""Comparação experimental V2/A. Executores históricos permanecem congelados."""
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
    Interrupcao, consenso, custo_standard, diagnosticar, ler_linhas,
    observar, plano as plano_v3, resumir, sha256,
)
import rubrica_suficiencia_v3 as rubrica_v3
from executar_experimento_v4 import manifesto as manifesto_v4, _pontuacao, _projetar
from alternativa_a import (DecisaoASemPendencia, DecisaoAComPendencia, PerdaConversao,
                           converter, verificar, evidenciar_texto)
from diagnostico_alternativa_a import atributos

BRACOS = ('v2', 'a')
PROMPT = ROOT / 'tests/fixtures/prompt_alternativa_a.txt'
DIAGNOSTICO = ROOT / 'tests/fixtures/diagnostico_alternativa_a.json'
CONGELAMENTO = ROOT / 'tests/fixtures/manifesto_alternativa_a.json'


def hashes_candidatos():
    artefatos = manifesto_v4()
    for p in (Path(__file__), PROMPT, DIAGNOSTICO, Path(__file__).with_name('alternativa_a.py'),
              Path(__file__).with_name('diagnostico_alternativa_a.py')):
        artefatos[str(p.relative_to(ROOT))] = sha256(p)
    return artefatos


def manifesto():
    artefatos = hashes_candidatos()
    if artefatos != json.loads(CONGELAMENTO.read_text()):
        raise ValueError('Artefatos V2/A divergem do congelamento')
    return artefatos


def plano():
    return {bloco: [[(*par[:-1], tuple('a' if v == 'v3' else v for v in par[-1])) for par in grupo]
                    for grupo in grupos] for bloco, grupos in plano_v3().items()}


def pontuar(r, turno, dados_auxiliares):
    item = _pontuacao(r, turno)
    if item:
        item['mensagem'] = dados_auxiliares.get('mensagem_sanitizada')
    return item


def executar(destino, chave, *, transporte=None, base_url='https://api.openai.com/v1',
             reserva_entrada=RESERVA_ENTRADA):
    hashes = manifesto()
    grupos = plano()
    spec = importlib.util.spec_from_file_location('verificador_historico_v2', ARQUIVO_V2)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    template = PROMPT.read_text().removesuffix('\n')
    metadados_turnos = json.loads(DIAGNOSTICO.read_text())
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
                    tem_pendencia = r['continuidade_aplicavel']
                    if r['braco'] == 'v2':
                        schema = v2._VerificacaoComPendencia if tem_pendencia else v2._VerificacaoSemPendencia
                    else:
                        schema = DecisaoAComPendencia if tem_pendencia else DecisaoASemPendencia
                    campos_esperados = set(schema.model_fields)
                    if (req.url.path != '/v1/chat/completions' or corpo.get('model') != 'gpt-6-luna'
                            or corpo.get('temperature') != 0 or corpo.get('reasoning_effort') != 'none'
                            or corpo.get('service_tier') != 'default' or corpo.get('max_completion_tokens') != TETO_SAIDA
                            or corpo.get('stream') is not False or funcao.get('strict') is not True
                            or campos != campos_esperados or funcao['name'] != schema.__name__):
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
                         projecao=observar(bruto, r['ferramenta']) if r['braco'] == 'v2' else {})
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
                        transporte_a = None
                        pendencia = tuple(turno['pendencia'])
                        try:
                            if braco == 'v2':
                                saida = v2.verificar_informacao_suficiente(llm, turno['pergunta'], pendencia)
                            else:
                                transporte_a = verificar(llm, turno['pergunta'], pendencia, template)
                                saida = converter(transporte_a, bool(pendencia))
                        except (OpenAIError, httpx.HTTPError, Interrupcao) as erro:
                            with trava:
                                parada = parada or 'falha_tecnica'
                            if not r['chamadas']:
                                return
                            r.update(resultado='api', codigo=type(erro).__name__)
                        except PerdaConversao as erro:
                            r.update(resultado='conversao', erro_conversao=str(erro))
                        except (ValidationError, OutputParserException, ValueError) as erro:
                            diag = diagnosticar(erro, r.get('projecao', {}))
                            if braco == 'a' and isinstance(erro, ValidationError):
                                regras = {'outro_sem_rotulo', 'rotulo_sem_outro', 'postagem_sem_aspecto',
                                          'extravio_exige_existencia', 'geografia_com_aspecto', 'fato_duplicado',
                                          'suficiente_com_requisitos_ou_mensagem', 'insuficiente_sem_requisitos_ou_mensagem'}
                                codigos = []
                                for detalhe in erro.errors(include_input=False, include_url=False):
                                    regra = str(detalhe.get('ctx', {}).get('error'))
                                    codigos.append(regra if regra in regras else detalhe['type'])
                                diag = {'etapa': 'pydantic_transporte_a', 'codigo': 'validacao_transporte',
                                        'regras': codigos}
                            r.update(resultado='estrutural', diagnostico=diag)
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
                        if r['resultado'] == 'estrutural':
                            transporte_a = None
                        auxiliares = atributos(r, turno, metadados_turnos[f'{caso}/{indice}'], transporte_a)
                        r['diagnostico_auxiliar'] = auxiliares
                        r['transporte_valido'] = r['resultado'] in ('valida', 'conversao')
                        r['adaptador'] = (
                            {'estado': r['resultado'], 'aspectos_sem_campo_interno': [
                                x.aspecto.value for x in transporte_a.requisitos if x.aspecto is not None]}
                            if transporte_a is not None else None
                        )
                        if r['resultado'] == 'conversao':
                            dados_transportados = ['outro' if x.fato.value == 'confirmacao_formal_extravio'
                                                  else x.fato.value for x in transporte_a.requisitos]
                            r['decisao_transporte'] = transporte_a.informacao_suficiente
                            # Pontuar a decisão e a continuidade observáveis sem inventar saída interna.
                            avaliacao = dict(r, resultado='valida', saida={
                                'informacao_suficiente': transporte_a.informacao_suficiente,
                                'continua_assunto_anterior': getattr(transporte_a, 'continua_assunto_anterior', None),
                                'dados_faltantes': dados_transportados,
                                'mensagem_esclarecimento': transporte_a.mensagem_esclarecimento,
                                'descricao_outro': None,
                            })
                            item = pontuar(avaliacao, turno, auxiliares)
                            for k in ('v3_comum', 'adjudicacao_id', 'adjudicacao_base'):
                                if k in avaliacao:
                                    r[k] = avaliacao[k]
                            r['v3_comum'].update(contrato_correto=False, tipo_falha='conversao', gravidade='alta')
                        else:
                            item = pontuar(r, turno, auxiliares)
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
            revisao = dict(r, resultado='valida', saida=dict(base['saida'], mensagem_esclarecimento=None, descricao_outro=None))
            rubrica_v3.revisar(revisao, turno, parecer=consenso(pareceres[r['adjudicacao_id']]),
                               descricao_validada=base['descricao_coerente'])
            r['v3_comum'] = {k: revisao[k] for k in PONTOS if k in revisao}
            if r['resultado'] == 'conversao':
                r['v3_comum'].update(contrato_correto=False, tipo_falha='conversao', gravidade='alta')

    rel = {}
    for bloco in ETAPAS:
        rel[bloco] = {}
        for braco in BRACOS:
            rr = [r for r in linhas if r['bloco'] == bloco and r['braco'] == braco]
            pontuadas = [dict(r, **r['v3_comum']) for r in rr]
            for r in pontuadas:
                if r['resultado'] == 'conversao':
                    r.update(resultado='valida', saida={'informacao_suficiente': r['decisao_transporte']})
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
            resumo['camadas'] = {
                'total': len(rr),
                'transporte_valido': sum(r['transporte_valido'] for r in rr),
                'conversao_admissivel': sum(r['resultado'] == 'valida' for r in rr) if braco == 'a' else None,
                'perda_impeditiva': sum(r['resultado'] == 'conversao' for r in rr),
                'perda_de_granularidade': sum(
                    r['resultado'] == 'valida' and bool((r.get('adaptador') or {}).get('aspectos_sem_campo_interno'))
                    for r in rr),
                'evidencia_textual_disponivel': sum(
                    r['diagnostico_auxiliar'].get('evidencia_textual') == 'disponivel' for r in rr),
                'problemas_auxiliares': {
                    k: dict(Counter(str(r['diagnostico_auxiliar'][k]) for r in rr))
                    for k in ('fato_incorreto', 'aspecto_incorreto', 'dependencia_incorreta', 'mensagem_incoerente')
                },
            }
            rel[bloco][braco] = resumo
    rel['implementacao_mesmo_gabarito_v3'] = {}
    for bloco in ETAPAS:
        pares = {(r['repeticao'], r['caso'], r['turno'], r['braco']): r
                 for r in linhas if r['bloco'] == bloco}
        rel['implementacao_mesmo_gabarito_v3'][bloco] = {
            campo: dict(Counter(
                f'{int(bool(v["v3_comum"].get(campo)))}-{int(bool(pares[(*k[:3], "a")]["v3_comum"].get(campo)))}'
                for k, v in pares.items() if k[-1] == 'v2'))
            for campo in ('suficiencia_correta', 'contrato_correto')
        }
    v2, a = (rel['regressao'][b] for b in BRACOS)
    avancos_roteiro = sum(v['contrato']['n'] > v2['por_roteiro'][k]['contrato']['n']
                          for k, v in a['por_roteiro'].items())
    custo_v2, custo_a = (r['custo_por_contrato_correto_usd'] for r in (v2, a))
    rel['triagem'] = {
        'metas_congeladas': all(
            all(criterio.values()) if isinstance(criterio, dict) else criterio
            for bloco in ETAPAS for criterio in rel[bloco]['a']['criterios'].values()),
        'zero_perdas_impeditivas': not any(rel[bloco]['a']['camadas']['perda_impeditiva'] for bloco in ETAPAS),
        'zero_liberacoes_indevidas': rel['controles']['a']['liberacao_indevida']['n'] == 0,
        'oito_contratos_em_dois_roteiros': a['contrato']['n'] - v2['contrato']['n'] >= 8 and avancos_roteiro >= 2,
        'sem_perda_de_suficiencia': a['suficiencia']['n'] >= v2['suficiencia']['n'],
        'custo_por_contrato': custo_a is not None and custo_v2 is not None and custo_a <= custo_v2,
    }
    rel['atende_avanco_automatico'] = all(rel['triagem'].values())
    rel['comparacao_para_revisao'] = {
        'ganho_liquido_contrato_regressao': a['contrato']['n'] - v2['contrato']['n'],
        'severidade_por_bloco': {bloco: {b: rel[bloco][b]['falhas_revisadas'] for b in BRACOS}
                                  for bloco in ETAPAS},
        'delta_custo_por_contrato_regressao_usd': custo_a - custo_v2
        if custo_a is not None and custo_v2 is not None else None,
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
