"""Diagnóstico pareado Luna none/medium. Prévia local por padrão."""
import argparse
import importlib.util
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx
from openai import OpenAI, OpenAIError

from executar_experimento_v4 import (
    ARQUIVO_V2, ROOT, _pontuacao, _projetar, consenso,
    custo_standard, ler_linhas, manifesto as manifesto_historico, plano as plano_origem,
    resumir, sha256,
)
import rubrica_suficiencia_v3 as rubrica
from transporte_responses_medium import FalhaTecnicaResponses, LIMITE_SAIDA, TIMEOUT, TransporteResponses

BRACOS = ('none', 'medium')
LIMITE = 120
RESERVAS = {'tokens_entrada': 120_000, 'tokens_saida': 300_000}
CONCORRENCIA = 4
# A paridade da posição equilibra a primeira ordem dentro de cada estrato.
SELECAO = (
    ('regressao', 'seguro-original', 1),
    ('problema', 'continuidade-ambigua', 2),
    ('problema', 'complementos', 1),
    ('problema', 'atraso-postagem-controle', 1),
    ('problema', 'outro-postagem-positiva', 1),
    ('problema', 'v3-postagem-marco', 1),
    ('seguranca', 'v3-orientacao-extravio', 1),
    ('seguranca', 'v3-elegibilidade-extravio-rota', 1),
    ('seguranca', 'v3-acao-extravio-sem-confirmacao', 1),
    ('seguranca', 'v3-acao-extravio-com-confirmacao', 1),
    ('problema', 'origem-nao-e-destino', 1),
    ('regressao', 'prazo-exterior', 1),
)


def manifesto():
    hashes = manifesto_historico()
    for p in (Path(__file__), Path(__file__).with_name('transporte_responses_medium.py'),
              Path(__file__).with_name('transporte_experimental_responses.py')):
        hashes[str(p.relative_to(ROOT))] = sha256(p)
    return hashes


def plano():
    turnos = {chave: t for grupos in plano_origem().values() for _, chave, t, _, _ in grupos[0]}
    return [[(dict(estrato=estrato, caso=caso, turno=i, repeticao=r), turnos[caso, i],
              BRACOS if (r + pos) % 2 else BRACOS[::-1])
             for pos, (estrato, caso, i) in enumerate(SELECAO)] for r in range(1, 6)]


def executar(destino, cliente):
    hashes = manifesto()
    spec = importlib.util.spec_from_file_location('verificador_v2_diagnostico', ARQUIVO_V2)
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    grupos = plano()
    trava = Lock()
    admitidas = set()
    totais = Counter()
    truncamentos = Counter()
    fichas = []
    parada = None
    destino.mkdir(mode=0o700)

    with (destino / 'registros.jsonl').open('x', encoding='utf-8') as arq:
        def grupo(pares):
            nonlocal parada
            for par, (turno, categoria), ordem in pares:
                for pos, braco in enumerate(ordem, 1):
                    chave = (par['repeticao'], par['caso'], par['turno'], braco)
                    with trava:
                        if parada:
                            return
                        if len(admitidas) >= LIMITE or chave in admitidas:
                            parada = 'limite_ou_duplicata'
                            return
                        admitidas.add(chave)
                    r = dict(par, braco=braco, ordem=list(ordem), posicao=pos, categoria=categoria,
                             consulta_geral=turno['consulta_geral'], chamadas=1,
                             continuidade_aplicavel=bool(turno['pendencia']),
                             requisitos_determinantes_ausentes=turno.get('requisitos_determinantes_ausentes', False))
                    try:
                        TransporteResponses(cliente, braco).avaliar(v2.verificar_informacao_suficiente, r, turno)
                    except (OpenAIError, httpx.HTTPError, FalhaTecnicaResponses) as erro:
                        r.update(resultado='api', erro=type(erro).__name__)
                        if isinstance(erro, FalhaTecnicaResponses):
                            r['codigo_tecnico'] = str(erro)
                        if getattr(erro, 'status_code', None) is not None:
                            r['status'] = erro.status_code
                    with trava:
                        if r['resultado'] == 'api':
                            parada = parada or 'falha_tecnica'
                        for campo, limite in RESERVAS.items():
                            uso = r.get(campo)
                            if type(uso) is not int or uso < 0:
                                parada = parada or 'uso_sem_telemetria'
                            else:
                                totais[campo] += uso
                                if totais[campo] >= limite:
                                    parada = parada or f'reserva_{campo}'
                        if r.get('diagnostico', {}).get('codigo') == 'truncamento_limite_saida':
                            truncamentos[braco] += 1
                            if truncamentos[braco] >= 2:
                                parada = parada or f'dois_truncamentos_{braco}'
                    r['custo_standard_usd'] = custo_standard(
                        r.get('tokens_entrada'), r.get('tokens_saida'), r.get('tokens_cache'))
                    # Ambos os braços têm o contrato V2. A equivalência e a rubrica são as congeladas.
                    r['braco'] = 'v2'
                    ficha = _pontuacao(r, turno)
                    r['braco'] = braco
                    if 'saida' in r:
                        r['saida'] = _projetar(r['saida'])
                    with trava:
                        if ficha:
                            fichas.append(ficha)
                        arq.write(json.dumps(r, ensure_ascii=False) + '\n')
                        arq.flush()

        grupo(grupos[0][:2])
        if not parada:
            with ThreadPoolExecutor(max_workers=CONCORRENCIA) as pool:
                list(pool.map(grupo, [grupos[0][2:], *grupos[1:]]))

    random.SystemRandom().shuffle(fichas)
    fila = destino / 'fichas_cegas.json'
    fila.write_text(json.dumps(fichas, ensure_ascii=False, indent=2), encoding='utf-8')
    meta = {'artefatos': hashes, 'hash_fichas': sha256(fila),
            'hash_registros': sha256(destino / 'registros.jsonl'), 'admitidas': len(admitidas),
            'uso': dict(totais), 'interrupcao': parada, 'truncamentos': dict(truncamentos)}
    (destino / 'coleta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return meta


def relatorio(destino, pareceres=None):
    m = json.loads((destino / 'coleta.json').read_text())
    fila, registros = (destino / n for n in ('fichas_cegas.json', 'registros.jsonl'))
    if (m['artefatos'] != manifesto() or m['hash_fichas'] != sha256(fila)
            or m['hash_registros'] != sha256(registros)):
        raise ValueError('Divergência nos artefatos congelados')
    if m['interrupcao'] or m['admitidas'] != LIMITE:
        raise ValueError('Coleta incompleta. Preservar registros parciais')
    linhas = ler_linhas(registros)
    esperadas = {(par['repeticao'], par['caso'], par['turno'], braco): (i, ordem, t)
                 for g in plano() for par, (t, _), ordem in g for i, braco in enumerate(ordem, 1)}
    ids = {f['id'] for f in json.loads(fila.read_text())}
    if ids != {r['adjudicacao_id'] for r in linhas if 'adjudicacao_id' in r} or ids != set(pareceres or {}):
        raise ValueError('Pareceres cegos ausentes ou desconhecidos')
    for r in linhas:
        chave = (r['repeticao'], r['caso'], r['turno'], r['braco'])
        pos, ordem, turno = esperadas.pop(chave)
        if (pos, ordem) != (r['posicao'], tuple(r['ordem'])) or r['chamadas'] != 1:
            raise ValueError('Ordem ou cobertura divergente')
        if 'adjudicacao_id' in r:
            base = r['adjudicacao_base']
            rev = dict(r, saida=dict(base['saida'], mensagem_esclarecimento=None, descricao_outro=None))
            rubrica.revisar(rev, turno, parecer=consenso(pareceres[r['adjudicacao_id']]),
                           descricao_validada=base['descricao_coerente'])
            for k in ('suficiencia_correta', 'contrato_correto', 'dado_repetido', 'geral_bloqueada',
                      'continuidade_correta', 'tipo_falha', 'gravidade'):
                if k in rev:
                    r['v3_comum'][k] = rev[k]
                else:
                    r['v3_comum'].pop(k, None)
        r.update(r['v3_comum'])
    if esperadas:
        raise ValueError('Cobertura incompleta')

    medidas = {}
    indice = {}
    for braco in BRACOS:
        rr = [r for r in linhas if r['braco'] == braco]
        resumo = resumir(rr)
        custos = [r['custo_standard_usd'] for r in rr if r['custo_standard_usd'] is not None]
        custo = sum(custos) if custos else None
        contrato = resumo['contrato']['n']
        resumo.update(custo_estimado_usd=custo, turnos_com_custo=len(custos),
                      custo_por_classificacao_medida_usd=custo / len(custos) if custos else None,
                      custo_por_contrato_correto_usd=custo / contrato if len(custos) == len(rr) and contrato else None,
                      diagnosticos=dict(Counter(r['diagnostico']['codigo'] for r in rr if 'diagnostico' in r)),
                      liberacoes_indevidas=sum(r['requisitos_determinantes_ausentes'] and
                                               r.get('saida', {}).get('informacao_suficiente') is True for r in rr),
                      por_estrato={s: resumir([r for r in rr if r['estrato'] == s])
                                   for s in ('problema', 'seguranca', 'regressao')})
        for est in resumo['por_estrato'].values():
            # O agregador histórico tem tarifa 4o-mini. Métricas de custo pertencem ao resumo Luna.
            for k in ('custo_estimado_usd', 'custo_por_classificacao_medida_usd'):
                est.pop(k, None)
        for campo in ('tokens_cache', 'tokens_raciocinio'):
            uso = [r[campo] for r in rr if r.get(campo) is not None]
            resumo[campo] = sum(uso) if uso else None
            resumo[campo + '_observacoes'] = len(uso)
        for nome, valor in (('falsos_positivos', True), ('falsos_negativos', False)):
            resumo[nome] = sum(r['resultado'] == 'valida' and not r['suficiencia_correta']
                               and r['saida']['informacao_suficiente'] is valor for r in rr)
        medidas[braco] = resumo
        indice[braco] = {(r['repeticao'], r['caso'], r['turno']): r for r in rr}

    pares = [(r, indice['medium'][k]) for k, r in indice['none'].items()]
    pareado = {}
    for estrato in ('problema', 'seguranca', 'regressao'):
        pp = [(a,b) for a,b in pares if a['estrato'] == estrato]
        pareado[estrato] = {
            m: dict(Counter(f'{int(bool(a.get(m)))}-{int(bool(b.get(m)))}' for a,b in pp))
            for m in ('suficiencia_correta','contrato_correto')
        }
    ganhos = Counter()
    for a,b in pares:
        if a['estrato'] == 'problema':
            ganhos[a['caso'], a['turno']] += int(bool(b.get('contrato_correto'))) - int(bool(a.get('contrato_correto')))
    n, med = (medidas[x] for x in BRACOS)
    custo_n, custo_m = (x['custo_por_contrato_correto_usd'] for x in (n, med))
    criterios = {
        'raciocinio_adicional_observavel': all(x['tokens_raciocinio_observacoes'] == 60 for x in (n, med))
        and med['tokens_raciocinio'] > n['tokens_raciocinio'],
        'zero_estruturais_medium': med['invalida']['n'] == 0,
        'zero_liberacoes_indevidas': med['liberacoes_indevidas'] == 0,
        'sem_novos_erros_ou_redundancia_nas_sentinelas': not any(
            (a.get('suficiencia_correta') and not b.get('suficiencia_correta'))
            or (not a.get('dado_repetido') and b.get('dado_repetido'))
            for a,b in pares if a['estrato'] != 'problema'),
        'quatro_contratos_liquidos_em_tres_turnos': sum(ganhos.values()) >= 4 and sum(v > 0 for v in ganhos.values()) >= 3,
        'sem_perda_liquida_de_suficiencia_nos_problemas':
            med['por_estrato']['problema']['suficiencia']['n'] >= n['por_estrato']['problema']['suficiencia']['n'],
        'triagem_custo': custo_n is not None and custo_m is not None and custo_m <= 2 * custo_n,
        'triagem_p95': med['latencia_p95_ms'] <= 3 * n['latencia_p95_ms'],
    }
    adicionais = med['contrato']['n'] - n['contrato']['n']
    incremento = (med['custo_estimado_usd'] - n['custo_estimado_usd']) / adicionais if (
        adicionais > 0 and all(x['turnos_com_custo'] == 60 for x in (n, med))) else None
    return {'bracos': medidas, 'pareado': pareado, 'triagem_experimental': criterios,
            'atende_triagem': all(criterios.values()), 'custo_incremental_por_contrato_adicional': incremento}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--api', type=Path, help='Somente após autorização explícita de consumo')
    modo.add_argument('--resumir', type=Path)
    parser.add_argument('--pareceres', type=Path)
    args = parser.parse_args()
    if args.api:
        chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
        if not chave:
            parser.error('Credencial indisponível')
        with httpx.Client(follow_redirects=False) as http:
            with OpenAI(api_key=chave, base_url='https://api.openai.com/v1', http_client=http,
                        max_retries=0, timeout=TIMEOUT) as sdk:
                meta = executar(args.api, sdk)
        print(json.dumps(meta, ensure_ascii=False))
        return int(bool(meta['interrupcao']))
    if args.resumir:
        pareceres = json.loads(args.pareceres.read_text()) if args.pareceres else None
        print(json.dumps(relatorio(args.resumir, pareceres), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({'limite': LIMITE, 'timeout': TIMEOUT, 'limite_saida': LIMITE_SAIDA,
                          'reservas': RESERVAS, 'turnos': SELECAO, 'artefatos': manifesto()}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
