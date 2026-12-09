"""Coleta pareada isolada. O modo padrão exibe o plano sem criar cliente."""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import httpx
from openai import OpenAI, OpenAIError

from executar_experimento_condicional import verificar_comparabilidade
from executar_experimento_d import conferir_cobertura, custo_standard, ler_linhas, resumir, sha256
from transporte_experimental_responses import FalhaTecnicaResponses, TransporteResponses

BRACOS = ('none', 'low')
REPETICOES = 10
LIMITE_REQUISICOES = 480
RESERVA_ENTRADA = 430_000
LIMITE_CONCORRENCIA = 4
REFERENCIA_CHAT = Path(__file__).resolve().parents[1] / 'logs/application/experimento_condicional_none.jsonl'
HASH_CHAT = 'c111c7f40478f332fbbb1e17e2abfc50fc39dd3194898b5705f7a94c54d84ea1'


def plano():
    casos, hashes = verificar_comparabilidade()
    if sha256(REFERENCIA_CHAT) != HASH_CHAT:
        raise ValueError('Referência Chat Completions divergente')
    hashes[REFERENCIA_CHAT.name] = HASH_CHAT
    turnos = [(caso, indice, turno) for caso in casos
              for indice, turno in enumerate(caso['turnos'], 1)]
    primeiro_sem = next(item for item in turnos if not item[2]['pendencia'])
    primeiro_com = next(item for item in turnos if item[2]['pendencia'])
    iniciais = [primeiro_sem, primeiro_com]
    turnos = iniciais + [item for item in turnos if item not in iniciais]
    grupos = []
    for repeticao in range(1, REPETICOES + 1):
        pares = []
        for posicao, (caso, indice, turno) in enumerate(turnos):
            ordem = BRACOS if (posicao + repeticao) % 2 == 1 else BRACOS[::-1]
            par = {'caso': caso['id'], 'categoria': caso['categoria'], 'turno': indice,
                   'repeticao': repeticao, 'consulta_geral': turno['consulta_geral'],
                   'continuidade_aplicavel': bool(turno['pendencia'])}
            pares.append((par, turno, ordem))
        grupos.append(pares)
    if sum(2 * len(grupo) for grupo in grupos) != LIMITE_REQUISICOES:
        raise ValueError('Cobertura divergente')
    for arquivo in (__file__, TransporteResponses.__module__ + '.py'):
        path = Path(__file__).with_name(Path(arquivo).name)
        hashes[f'tests/{path.name}'] = sha256(path)
    return grupos, hashes


def executar(destino, cliente):
    grupos, hashes = plano()
    trava = Lock()
    enviadas = set()
    entrada_reportada = 0
    parada = None

    with destino.open('x', encoding='utf-8') as arquivo:
        def executar_pares(pares):
            nonlocal entrada_reportada, parada
            for par, turno, ordem in pares:
                for posicao, esforco in enumerate(ordem, 1):
                    chave = (par['repeticao'], par['caso'], par['turno'], esforco)
                    with trava:
                        if parada is not None:
                            return
                        if entrada_reportada >= RESERVA_ENTRADA:
                            parada = 'reserva_entrada'
                            return
                        if chave in enviadas or len(enviadas) >= LIMITE_REQUISICOES:
                            parada = 'limite_ou_duplicata'
                            return
                        enviadas.add(chave)
                    registro = dict(par, conjunto='A', braco=esforco, ordem=list(ordem),
                                    posicao=posicao, chamadas=1, artefatos_sha256=hashes)
                    try:
                        TransporteResponses(cliente, esforco).avaliar(registro, turno)
                    except (OpenAIError, httpx.HTTPError, FalhaTecnicaResponses) as erro:
                        registro.update(resultado='api', diagnostico={
                            'etapa': 'transporte', 'codigo': type(erro).__name__, 'regra': None,
                        })
                        if isinstance(erro, OpenAIError):
                            registro['status'] = getattr(erro, 'status_code', None)
                    entrada = registro.get('tokens_entrada')
                    registro['custo_standard_usd'] = custo_standard(
                        entrada, registro.get('tokens_saida'), registro.get('tokens_cache'))
                    with trava:
                        if registro['resultado'] == 'api':
                            parada = parada or 'falha_tecnica'
                        elif type(entrada) is not int or entrada < 0:
                            parada = parada or 'entrada_sem_telemetria'
                        if type(entrada) is int and entrada >= 0:
                            entrada_reportada += entrada
                        registro['motivo_interrupcao'] = parada
                        arquivo.write(json.dumps(registro, ensure_ascii=False) + '\n')
                        arquivo.flush()

        executar_pares(grupos[0][:2])
        if parada is None:
            with ThreadPoolExecutor(max_workers=LIMITE_CONCORRENCIA) as pool:
                list(pool.map(executar_pares, [grupos[0][2:], *grupos[1:]]))

    return {'requisicoes': len(enviadas), 'tokens_entrada_reportados': entrada_reportada,
            'motivo_interrupcao': parada, 'completo': len(enviadas) == LIMITE_REQUISICOES and parada is None}


def relatorio(destino):
    linhas = ler_linhas(destino)
    grupos, _ = plano()
    esperadas = {(par['repeticao'], par['caso'], par['turno'], esforco): (list(ordem), i)
                 for grupo in grupos for par, _, ordem in grupo
                 for i, esforco in enumerate(ordem, 1)}
    observadas = {(r['repeticao'], r['caso'], r['turno'], r['braco']): (r['ordem'], r['posicao'])
                  for r in linhas}
    if len(linhas) != LIMITE_REQUISICOES or observadas != esperadas or any(
            r['motivo_interrupcao'] or r['resultado'] == 'api' for r in linhas):
        raise ValueError('Coleta interrompida ou cobertura e ordem divergentes')
    medidas = {}
    pares = {}
    for esforco in BRACOS:
        registros = [r for r in linhas if r['braco'] == esforco]
        conferir_cobertura(registros)
        pares[esforco] = {(r['repeticao'], r['caso'], r['turno']): r for r in registros}
        resumo = resumir(registros)
        precificados = [r['custo_standard_usd'] for r in registros if r['custo_standard_usd'] is not None]
        custo = sum(precificados) if precificados else None
        erros = [r for r in registros if r['resultado'] == 'valida' and not r['suficiencia_correta']]
        resumo.update(custo_estimado_usd=custo, turnos_com_custo=len(precificados),
                      custo_por_classificacao_medida_usd=custo / len(precificados) if precificados else None,
                      custo_por_contrato_correto_usd=custo / resumo['contrato']['n']
                      if len(precificados) == len(registros) and resumo['contrato']['n'] else None,
                      falsos_positivos=sum(r['saida']['informacao_suficiente'] for r in erros),
                      falsos_negativos=sum(not r['saida']['informacao_suficiente'] for r in erros),
                      diagnosticos=dict(Counter(r['diagnostico']['codigo'] for r in registros if 'diagnostico' in r)))
        for campo in ('tokens_cache', 'tokens_raciocinio'):
            valores = [r[campo] for r in registros if r.get(campo) is not None]
            resumo[campo] = sum(valores) if valores else None
            resumo[f'{campo}_observacoes'] = len(valores)
        resumo['aceitacao'] = {
            metrica: resumo[metrica]['taxa'] is not None and comparador(resumo[metrica]['taxa'])
            for metrica, comparador in {
                'suficiencia': lambda taxa: taxa >= .95, 'contrato': lambda taxa: taxa >= .90,
                'invalida': lambda taxa: taxa == 0, 'repetiu_dado': lambda taxa: taxa == 0,
                'continuidade': lambda taxa: taxa >= .95, 'geral_bloqueada': lambda taxa: taxa == 0,
            }.items()
        }
        for grupo in ('por_categoria', 'por_repeticao'):
            resumo['aceitacao'][grupo] = {k: v['suficiencia']['taxa'] >= .90
                                          for k, v in resumo[grupo].items()}
        for campo in ('modelo_retornado', 'fingerprint', 'tier_retornado', 'status_resposta'):
            resumo[f'distribuicao_{campo}'] = dict(Counter(r.get(campo) or 'indisponivel' for r in registros))
        resumo['recortes'] = {}
        for caso in ('composta-extravio', 'extravio-nacional-ou-internacional', 'complementos'):
            recorte = [r for r in registros if r['caso'] == caso]
            resumo['recortes'][caso] = {
                turno: {
                    'total': sum(r['turno'] == turno for r in recorte),
                    'suficiencia_correta': sum(r.get('suficiencia_correta', False) for r in recorte if r['turno'] == turno),
                    'contrato_correto': sum(r.get('contrato_correto', False) for r in recorte if r['turno'] == turno),
                    'invalidas': sum(r['resultado'] == 'estrutural' for r in recorte if r['turno'] == turno),
                    'falsos_positivos': sum(r['saida']['informacao_suficiente'] for r in erros
                                            if r['caso'] == caso and r['turno'] == turno),
                }
                for turno in sorted({r['turno'] for r in recorte})
            }
        medidas[esforco] = resumo
    comparacao = {}
    for campo in ('suficiencia_correta', 'contrato_correto'):
        comparacao[campo] = dict(Counter(
            f'{int(bool(pares["none"][chave].get(campo)))}-{int(bool(pares["low"][chave].get(campo)))}'
            for chave in pares['none']))
    delta = {}
    for metrica in ('suficiencia', 'contrato', 'invalida', 'repetiu_dado', 'continuidade', 'geral_bloqueada'):
        a, b = (medidas[braco][metrica]['taxa'] for braco in BRACOS)
        delta[metrica] = 100 * (b - a) if a is not None and b is not None else None
    historico = resumir(ler_linhas(REFERENCIA_CHAT))
    return {'bracos': medidas, 'comparacao_pareada_none_low': comparacao, 'delta_pp': delta,
            'historico_chat_secundario': {k: historico[k] for k in delta}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group()
    modo.add_argument('--api', action='store_true')
    modo.add_argument('--resumir', type=Path)
    parser.add_argument('--relatorio', type=Path)
    args = parser.parse_args()
    if args.resumir:
        print(json.dumps(relatorio(args.resumir), ensure_ascii=False, indent=2))
        return 0
    if not args.api:
        grupos, hashes = plano()
        print(json.dumps({'repeticoes': len(grupos), 'requisicoes': LIMITE_REQUISICOES,
                          'pares_iniciais': [par for par, _, _ in grupos[0][:2]],
                          'artefatos_sha256': hashes}, ensure_ascii=False))
        return 0
    if args.relatorio is None:
        parser.error('--api exige --relatorio')
    chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
    if not chave:
        parser.error('Credencial indisponível')
    args.relatorio.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=False) as http:
        with OpenAI(api_key=chave, base_url='https://api.openai.com/v1', http_client=http, max_retries=0) as cliente:
            resultado = executar(args.relatorio, cliente)
    print(json.dumps(resultado))
    return 0 if resultado['completo'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
