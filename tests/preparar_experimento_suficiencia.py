"""Prévia local e cálculo de métricas. Este módulo não chama a API."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
HOLDOUT_HASH = '6d7c910fff93a530d457d18813a9cdde0effcd1609f13488d8ce658696e2da6f'


def carregar(conjunto):
    if conjunto == 'A':
        return json.loads((FIXTURES / 'regressao_suficiencia_v2.json').read_text())
    bruto = (FIXTURES / 'holdout_suficiencia_v1.json').read_bytes()
    if hashlib.sha256(bruto).hexdigest() != HOLDOUT_HASH:
        raise ValueError('O holdout não corresponde ao conjunto congelado')
    return json.loads(bruto)['casos']


class BracoPromptV1:
    """Adaptador experimental. Reaproveita o schema e os validadores do verificador."""

    def __init__(self, modelo):
        self.modelo = modelo

    def with_structured_output(self, *args, **kwargs):
        estruturado = self.modelo.with_structured_output(*args, **kwargs)
        template = (FIXTURES / 'prompt_suficiencia_v1.txt').read_text()

        class ComTemplateV1:
            def invoke(self, prompt):
                _, separador, entrada = prompt.rpartition('\nEntrada: ')
                if not separador:
                    raise ValueError('Marcador de entrada ausente')
                conversa = json.loads(entrada)
                if set(conversa) != {'pendencia', 'mensagem_atual'}:
                    raise ValueError('Formato de entrada inesperado')
                return estruturado.invoke(template.format(entrada=entrada))

        return ComTemplateV1()


def pontuar_turno(turno, saida, *, mensagem_coerente, descricao_coerente, dado_repetido):
    alternativas = turno['alternativas']
    dados = set(saida['dados_faltantes'])
    suficiente = saida['informacao_suficiente']
    continua = saida['continua_assunto_anterior']
    decisao_correta = any(suficiente == (not alt['dados']) for alt in alternativas)
    continuidade_correta = any(continua is alt['continua'] for alt in alternativas)
    alternativa_correta = any(
        suficiente == (not alt['dados']) and continua is alt['continua']
        and dados == set(alt['dados']) for alt in alternativas
    )
    return {
        'suficiencia_correta': decisao_correta,
        'contrato_correto': (alternativa_correta and mensagem_coerente
                             and descricao_coerente and not dado_repetido),
        'dado_repetido': dado_repetido,
        'geral_bloqueada': turno['consulta_geral'] and not suficiente,
        'continuidade_correta': continuidade_correta,
    }


def resumir(linhas):
    """Agrega um único braço e conjunto. Cada linha contém revisão semântica já reconciliada."""
    if not linhas:
        raise ValueError('Sem turnos')
    resultados = Counter(linha['resultado'] for linha in linhas)
    if set(resultados) - {'valida', 'estrutural', 'api', 'dependente'}:
        raise ValueError('Resultado não reconhecido')
    validas = [linha for linha in linhas if linha['resultado'] == 'valida']
    for linha in validas:
        for campo in ('suficiencia_correta', 'contrato_correto', 'dado_repetido',
                      'geral_bloqueada', 'continuidade_correta'):
            if type(linha[campo]) is not bool:
                raise ValueError(f'Revisão booleana ausente: {campo}')
    tentadas = [linha for linha in linhas if linha['resultado'] != 'dependente']
    latencias = sorted(linha['latencia_ms'] for linha in tentadas if linha.get('latencia_ms') is not None)
    continuidades = [linha for linha in linhas if linha['continuidade_aplicavel']]
    gerais = [linha for linha in linhas if linha['consulta_geral']]
    n = len(linhas)

    def proporcao(numerador, denominador):
        return {'n': numerador, 'total': denominador,
                'taxa': numerador / denominador if denominador else None}

    def metricas_grupo(campo):
        grupos = {}
        for linha in linhas:
            grupos.setdefault(linha[campo], []).append(linha)
        medidas_grupos = {}
        for grupo, registros in grupos.items():
            corretos = [l for l in registros if l['resultado'] == 'valida']
            tempos = sorted(l['latencia_ms'] for l in registros
                            if l['resultado'] != 'dependente' and l.get('latencia_ms') is not None)
            medidas_grupos[grupo] = {
                'suficiencia': proporcao(sum(l['suficiencia_correta'] for l in corretos), len(registros)),
                'contrato': proporcao(sum(l['contrato_correto'] for l in corretos), len(registros)),
                'roteiros_distintos': len({l['caso'] for l in registros}),
                'resultados': dict(Counter(l['resultado'] for l in registros)),
                'chamadas': sum(l.get('chamadas', 0) for l in registros),
                'tokens_entrada': sum(l.get('tokens_entrada') or 0 for l in registros),
                'tokens_saida': sum(l.get('tokens_saida') or 0 for l in registros),
                'latencias_medidas': len(tempos),
                'latencia_media_ms': mean(tempos) if tempos else None,
                'latencia_p95_ms': tempos[math.ceil(.95 * len(tempos)) - 1] if tempos else None,
            }
        return medidas_grupos

    medidas = {
        'suficiencia': proporcao(sum(l['suficiencia_correta'] for l in validas), n),
        'contrato': proporcao(sum(l['contrato_correto'] for l in validas), n),
        'invalida': proporcao(resultados['estrutural'], resultados['estrutural'] + len(validas)),
        'repetiu_dado': proporcao(sum(l['dado_repetido'] for l in validas), len(validas)),
        'continuidade': proporcao(sum(l['continuidade_correta'] for l in continuidades if l['resultado'] == 'valida'), len(continuidades)),
        'geral_sem_saida_valida': sum(l['resultado'] != 'valida' for l in gerais),
        'geral_bloqueada': proporcao(sum(l['geral_bloqueada'] for l in gerais if l['resultado'] == 'valida'), len(gerais)),
        'por_categoria': metricas_grupo('categoria'),
        'por_roteiro': metricas_grupo('caso'),
        'por_repeticao': metricas_grupo('repeticao'),
        'falhas_por_tipo': dict(resultados),
        'falhas_revisadas': dict(Counter(f'{l["tipo_falha"]}/{l["gravidade"]}'
                                        for l in linhas if l.get('tipo_falha'))),
        'chamadas': sum(l.get('chamadas', 0) for l in linhas),
        'latencia_media_ms': mean(latencias) if latencias else None,
        'latencia_p95_ms': latencias[math.ceil(.95 * len(latencias)) - 1] if latencias else None,
        'latencias_medidas': len(latencias),
    }
    com_uso = [l for l in tentadas if l.get('tokens_entrada') is not None and l.get('tokens_saida') is not None]
    entrada = sum(l['tokens_entrada'] for l in com_uso)
    saida = sum(l['tokens_saida'] for l in com_uso)
    custo = (entrada * .15 + saida * .60) / 1_000_000
    medidas.update(tokens_entrada=entrada, tokens_saida=saida, turnos_com_uso=len(com_uso),
                   custo_estimado_usd=custo,
                   custo_por_classificacao_medida_usd=custo / len(com_uso) if com_uso else None)
    return medidas


def conferir_cobertura(linhas):
    conjunto = linhas[0]['conjunto']
    if conjunto not in {'A', 'B'}:
        raise ValueError('Conjunto não reconhecido')
    repeticoes = 10 if conjunto == 'A' else 5
    esperadas = {
        (r, c['id'], i): (c['categoria'], bool(t.get('consulta_geral')), i > 1)
        for c in carregar(conjunto)
        for r in range(1, repeticoes + 1)
        for i, t in enumerate(c['turnos'], 1)
    }
    chaves = [(l['repeticao'], l['caso'], l['turno']) for l in linhas]
    if len(chaves) != len(esperadas) or set(chaves) != set(esperadas):
        raise ValueError('Cobertura incompleta, duplicada ou fora do plano')
    for linha, chave in zip(linhas, chaves, strict=True):
        if (linha['categoria'], linha['consulta_geral'],
                linha['continuidade_aplicavel']) != esperadas[chave]:
            raise ValueError(f'Metadados de rubrica incorretos: {chave}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument('--prever', choices=('A', 'B'))
    grupo.add_argument('--resumir', type=Path)
    args = parser.parse_args()
    if args.prever:
        casos = carregar(args.prever)
        print(json.dumps({
            'conjunto': args.prever, 'roteiros': len(casos),
            'turnos': sum(len(c['turnos']) for c in casos),
            'categorias': dict(Counter(c['categoria'] for c in casos)),
        }, ensure_ascii=False))
        return
    linhas = [json.loads(linha) for linha in args.resumir.read_text().splitlines()]
    if len({(l['conjunto'], l['braco']) for l in linhas}) != 1:
        parser.error('Separe conjunto e braço antes de agregar')
    conferir_cobertura(linhas)
    print(json.dumps(resumir(linhas), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
