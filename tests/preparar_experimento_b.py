"""Preparação e agregação locais do Experimento B. Nenhum cliente de API é criado aqui."""
import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from pydantic import BaseModel, ConfigDict, StrictBool

from preparar_experimento_suficiencia import FIXTURES, carregar

SNAPSHOT = 'gpt-4o-mini-2024-07-18'
REPETICOES = 10
FORMATO = {
    'A': 'Responda somente SIM se a informação for suficiente ou NÃO se for insuficiente.',
    'B': 'Retorne apenas informacao_suficiente: true se a informação for suficiente ou false se for insuficiente.',
}


class DecisaoMinima(BaseModel):
    model_config = ConfigDict(extra='forbid')

    informacao_suficiente: StrictBool


def prompt(braco, entrada):
    regras = (FIXTURES / 'experimento_b_politicas.txt').read_text(encoding='utf-8').rstrip('\n')
    dados = json.dumps({'mensagem_atual': entrada}, ensure_ascii=False)
    return f'{regras}\n\n{FORMATO[braco]}\n\nEntrada: {dados}'


def parse_textual(conteudo):
    if not isinstance(conteudo, str):
        raise ValueError('Saída textual inválida')
    palavra = conteudo.strip()
    if palavra not in {'SIM', 'NÃO'}:
        raise ValueError('Veredito textual inválido')
    return palavra == 'SIM'


def classificar(braco, modelo, entrada):
    """Uma invocação, com modelo injetado. Preserva metadados mesmo se o parse falhar."""
    mensagem = prompt(braco, entrada)
    if braco == 'A':
        raw = modelo.invoke(mensagem)
        try:
            decisao = parse_textual(raw.content)
        except ValueError:
            decisao = None
    elif braco == 'B':
        resposta = modelo.with_structured_output(
            DecisaoMinima, method='function_calling', strict=True, include_raw=True
        ).invoke(mensagem)
        raw = resposta['raw']
        parsed = resposta['parsed']
        decisao = (parsed.informacao_suficiente
                   if resposta['parsing_error'] is None and isinstance(parsed, DecisaoMinima)
                   else None)
    else:
        raise ValueError('Braço desconhecido')
    metadados = raw.response_metadata
    uso = raw.usage_metadata or {}
    return {
        'decisao': decisao, 'resultado': 'invalida' if decisao is None else 'valida',
        'tokens_entrada': uso.get('input_tokens'), 'tokens_saida': uso.get('output_tokens'),
        'snapshot': metadados.get('model_name'), 'fingerprint': metadados.get('system_fingerprint'),
    }


def plano():
    for repeticao in range(1, REPETICOES + 1):
        ordem = ('A', 'B') if repeticao % 2 else ('B', 'A')
        for caso in carregar('A'):
            turno = caso['turnos'][0]
            esperadas = {not alt['dados'] for alt in turno['alternativas']}
            if turno['pendencia'] or len(esperadas) != 1:
                raise ValueError(f'Primeiro turno sem gabarito binário inequívoco: {caso["id"]}')
            for braco in ordem:
                yield {
                    'repeticao': repeticao, 'roteiro': caso['id'], 'categoria': caso['categoria'],
                    'braco': braco, 'entrada': turno['pergunta'],
                    'esperada': next(iter(esperadas)),
                    'consulta_geral': turno['consulta_geral'],
                }


def _medir(linhas):
    n = len(linhas)
    validas = [l for l in linhas if l['resultado'] == 'valida']
    acertos = sum(l['decisao'] is l['esperada'] for l in validas)
    gerais = [l for l in linhas if l['consulta_geral']]
    tempos = sorted(l['latencia_ms'] for l in linhas if l.get('latencia_ms') is not None)
    com_uso = [l for l in linhas if l.get('tokens_entrada') is not None and l.get('tokens_saida') is not None]
    entrada = sum(l['tokens_entrada'] for l in com_uso)
    saida = sum(l['tokens_saida'] for l in com_uso)
    custo = (entrada * .15 + saida * .60) / 1_000_000
    invalidas = sum(l['resultado'] == 'invalida' for l in linhas)
    return {
        'acertos': acertos, 'planejadas': n, 'assertividade': acertos / n,
        'falsos_positivos': sum(l['decisao'] and not l['esperada'] for l in validas),
        'falsos_negativos': sum(not l['decisao'] and l['esperada'] for l in validas),
        'positivos_esperados': sum(l['esperada'] for l in linhas),
        'negativos_esperados': sum(not l['esperada'] for l in linhas),
        'sem_decisao_por_gabarito': dict(Counter(str(l['esperada']) for l in linhas if l['resultado'] != 'valida')),
        'invalidas': invalidas, 'respostas_avaliaveis': len(validas) + invalidas,
        'falhas_api': sum(l['resultado'] == 'api' for l in linhas),
        'gerais_bloqueadas': sum(l['consulta_geral'] and not l['decisao'] for l in validas),
        'gerais_planejadas': len(gerais),
        'gerais_sem_decisao': sum(l['resultado'] != 'valida' for l in gerais),
        'tokens_entrada': entrada, 'tokens_saida': saida, 'medicoes_uso': len(com_uso),
        'custo_estimado_usd': custo,
        'custo_por_classificacao_com_uso_usd': custo / len(com_uso) if com_uso else None,
        'chamadas': sum(l['chamadas'] for l in linhas),
        'latencia_media_ms': mean(tempos) if tempos else None,
        'latencia_p95_ms': tempos[math.ceil(.95 * len(tempos)) - 1] if tempos else None,
        'latencias_medidas': len(tempos),
        'snapshots': dict(Counter(l.get('snapshot') or 'ausente' for l in linhas)),
        'fingerprints': dict(Counter(l.get('fingerprint') or 'ausente' for l in linhas)),
    }


def resumir(linhas):
    def chave(l):
        return l['braco'], l['repeticao'], l['roteiro']

    previstas = {chave(l): l for l in plano()}
    recebidas = {chave(l): l for l in linhas}
    if recebidas.keys() != previstas.keys() or len(linhas) != len(previstas):
        raise ValueError('Relatório incompleto, duplicado ou fora do plano')
    pares = defaultdict(dict)
    por_braco = {'A': [], 'B': []}
    for k, l in recebidas.items():
        p = previstas[k]
        if (l['resultado'] not in {'valida', 'invalida', 'api'}
                or type(l['chamadas']) is not int or l['chamadas'] not in (0, 1)
                or (l['resultado'] == 'valida' and type(l['decisao']) is not bool)
                or (l['resultado'] != 'valida' and l['decisao'] is not None)):
            raise ValueError(f'Registro incoerente em {k}')
        correto = l['resultado'] == 'valida' and l['decisao'] is p['esperada']
        pares[k[1:]][k[0]] = correto
        por_braco[k[0]].append(l | {f: p[f] for f in ('esperada', 'consulta_geral', 'categoria')})
    medidas = {}
    for braco, registros in por_braco.items():
        medidas[braco] = _medir(registros)
        for campo in ('categoria', 'roteiro', 'repeticao'):
            grupos = defaultdict(list)
            for l in registros:
                grupos[l[campo]].append(l)
            medidas[braco]['por_' + campo] = {g: _medir(rs) for g, rs in grupos.items()}
    combinacoes = Counter((p['A'], p['B']) for p in pares.values())
    return {
        'bracos': medidas, 'pares': len(pares),
        'delta_assertividade_pp': 100 * (medidas['B']['assertividade'] - medidas['A']['assertividade']),
        'ambos_corretos': combinacoes[True, True], 'so_a': combinacoes[True, False],
        'so_b': combinacoes[False, True], 'ambos_errados': combinacoes[False, False],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument('--prever', action='store_true')
    modo.add_argument('--prompt', choices=FORMATO)
    modo.add_argument('--resumir', type=Path)
    args = parser.parse_args()
    if args.prever:
        itens = list(plano())
        print(json.dumps({'snapshot_proposto': SNAPSHOT, 'repeticoes': REPETICOES,
                          'por_braco': dict(Counter(l['braco'] for l in itens)),
                          'roteiros': len({l['roteiro'] for l in itens}),
                          'consultas_gerais_por_braco_e_repeticao': sum(
                              l['consulta_geral'] for l in itens if l['braco']=='A' and l['repeticao']==1
                          )}, ensure_ascii=False))
    elif args.prompt:
        print(prompt(args.prompt, '<mensagem atual>'))
    else:
        linhas = [json.loads(l) for l in args.resumir.read_text().splitlines()]
        print(json.dumps(resumir(linhas), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
