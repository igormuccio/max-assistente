"""Planejamento local do Experimento C. Não cria um cliente de API."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ConfigDict, model_validator

from preparar_experimento_b import DecisaoMinima, FIXTURES, SNAPSHOT, _medir, plano as plano_b

sys.path.insert(0, str(FIXTURES.parents[1] / 'src'))
from verificacao_llm import DadoFaltante, VerificacaoInformacao


class DecisaoIntermediaria(DecisaoMinima):
    model_config = ConfigDict(title='DecisaoMinima', extra='forbid', str_strip_whitespace=True)

    dados_faltantes: list[DadoFaltante]
    descricao_outro: str | None

    @model_validator(mode='after')
    def validar_coerencia(self):
        dados = self.dados_faltantes
        if len(set(dados)) != len(dados):
            raise ValueError('dados_faltantes contém categorias repetidas')
        if self.informacao_suficiente != (not dados):
            raise ValueError('informacao_suficiente incompatível com dados_faltantes')
        if DadoFaltante.OUTRO in dados:
            if not self.descricao_outro:
                raise ValueError('OUTRO exige descrição')
        elif self.descricao_outro is not None:
            raise ValueError('A descrição só se aplica a OUTRO')
        return self


class DecisaoCompleta(VerificacaoInformacao):
    model_config = ConfigDict(title='DecisaoMinima', extra='forbid', str_strip_whitespace=True)


BRAÇOS = {'minimo': DecisaoMinima, 'intermediario': DecisaoIntermediaria, 'completo': DecisaoCompleta}
DECISAO = 'Retorne informacao_suficiente: true se a informação for suficiente ou false se for insuficiente.'
CATEGORIAS = (
    'Se suficiente, use dados_faltantes=[]; se insuficiente, liste apenas as categorias necessárias, '
    'sem duplicatas. Use outro apenas para requisito expresso não representado no enum. Nesse caso, '
    'descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo '
    'cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.'
)
COMPLEMENTO = (
    'Se suficiente, use mensagem_esclarecimento=null. Se insuficiente, use mensagem_esclarecimento '
    'para uma pergunta breve em português sobre os dados indicados. Não há pendência nesta entrada; '
    'use continua_assunto_anterior=null.'
)


def prompt(braco, entrada):
    regras = (FIXTURES / 'experimento_b_politicas.txt').read_text(encoding='utf-8').rstrip('\n')
    instrucoes = [DECISAO]
    if braco in {'intermediario', 'completo'}:
        instrucoes.append(CATEGORIAS)
    if braco == 'completo':
        instrucoes.append(COMPLEMENTO)
    dados = json.dumps({'mensagem_atual': entrada}, ensure_ascii=False)
    return f'{regras}\n\n' + '\n'.join(instrucoes) + f'\n\nEntrada: {dados}'


def classificar(braco, modelo, entrada):
    schema = BRAÇOS[braco]
    resposta = modelo.with_structured_output(
        schema, method='function_calling', strict=True, include_raw=True
    ).invoke(prompt(braco, entrada))
    raw, parsed = resposta['raw'], resposta['parsed']
    valido = resposta['parsing_error'] is None and isinstance(parsed, schema)
    erro = None
    if not valido:
        erro = type(resposta['parsing_error']).__name__ if resposta['parsing_error'] else 'SaidaAusente'
    elif braco == 'completo' and parsed.continua_assunto_anterior is not None:
        valido, erro = False, 'ContinuidadePreenchidaSemPendencia'
    # Diagnóstico independente do crédito principal. Só lê o booleano literal.
    chamadas = raw.tool_calls
    valor = chamadas[0]['args'].get('informacao_suficiente') if len(chamadas) == 1 else None
    uso = raw.usage_metadata or {}
    meta = raw.response_metadata
    return {
        'resultado': 'valida' if valido else 'invalida',
        'decisao': parsed.informacao_suficiente if valido else None,
        'decisao_diagnostica': valor if not valido and type(valor) is bool else None,
        'saida': parsed.model_dump(mode='json') if valido else None,
        'erro': erro, 'tokens_entrada': uso.get('input_tokens'),
        'tokens_saida': uso.get('output_tokens'), 'snapshot': meta.get('model_name'),
        'fingerprint': meta.get('system_fingerprint'),
    }


def plano():
    ordens = list(permutations(BRAÇOS))
    for i, item in enumerate(l for l in plano_b() if l['braco'] == 'B'):
        for braco in ordens[i % len(ordens)]:
            yield item | {'braco': braco}


def resumir(linhas):
    def chave(linha):
        return linha['repeticao'], linha['roteiro'], linha['braco']

    previstas = {chave(linha): linha for linha in plano()}
    recebidas = {chave(linha): linha for linha in linhas}
    if len(linhas) != len(previstas) or recebidas.keys() != previstas.keys():
        raise ValueError('Relatório incompleto, duplicado ou fora do plano')
    grupos = defaultdict(list)
    pareados = defaultdict(dict)
    for k, l in recebidas.items():
        if (l['resultado'] not in {'valida', 'invalida', 'api'}
                or type(l['chamadas']) is not int or l['chamadas'] not in (0, 1)
                or (l['resultado'] == 'valida' and type(l['decisao']) is not bool)
                or (l['resultado'] != 'valida' and l['decisao'] is not None)):
            raise ValueError(f'Registro incoerente em {k}')
        regra = previstas[k]
        linha = l | {f: regra[f] for f in ('esperada', 'consulta_geral', 'categoria')}
        grupos[k[2]].append(linha)
        pareados[k[:2]][k[2]] = linha
    resumo = {}
    for braco, registros in grupos.items():
        m = _medir(registros)
        for campo in ('roteiro', 'categoria', 'repeticao', 'fingerprint'):
            grupos_campo = defaultdict(list)
            for linha in registros:
                grupos_campo[linha.get(campo) or 'ausente'].append(linha)
            m['por_' + campo] = {g: _medir(rs) for g, rs in grupos_campo.items()}
        campos = {'intermediario': ('categorias_adequadas', 'descricao_outro_adequada'),
                  'completo': ('categorias_adequadas', 'descricao_outro_adequada',
                               'mensagem_adequada', 'continuidade_nula')}.get(braco, ())
        m['qualidade_adicional'] = {
            campo: {'corretas': sum(l.get(campo) is True for l in registros),
                    'revisadas': sum(type(l.get(campo)) is bool for l in registros)}
            for campo in campos
        }
        resumo[braco] = m
    contrastes = {}
    for a, b in [('minimo', 'intermediario'), ('intermediario', 'completo'), ('minimo', 'completo')]:
        contagens = Counter()
        sobreposicao = Counter()
        for par in pareados.values():
            va, vb = par[a], par[b]
            correto_a = va['resultado'] == 'valida' and va['decisao'] is va['esperada']
            correto_b = vb['resultado'] == 'valida' and vb['decisao'] is vb['esperada']
            chave_par = ('ambos' if correto_a and correto_b else 'so_primeiro' if correto_a
                         else 'so_segundo' if correto_b else 'nenhum')
            contagens[chave_par] += 1
            if va.get('fingerprint') and va['fingerprint'] == vb.get('fingerprint'):
                sobreposicao[chave_par] += 1
        contrastes[a + '_vs_' + b] = {
            'pares': dict(contagens), 'pares_mesmo_fingerprint': dict(sobreposicao),
            'delta_pp': 100 * (resumo[b]['assertividade'] - resumo[a]['assertividade']),
        }
    return {'braços': resumo, 'contrastes': contrastes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modo = parser.add_mutually_exclusive_group(required=True)
    modo.add_argument('--prever', action='store_true')
    modo.add_argument('--prompt', choices=BRAÇOS)
    modo.add_argument('--schema', choices=BRAÇOS)
    modo.add_argument('--resumir', type=Path)
    args = parser.parse_args()
    if args.prever:
        itens = list(plano())
        print(json.dumps({'snapshot_proposto': SNAPSHOT, 'total': len(itens),
                          'por_braco': dict(Counter(l['braco'] for l in itens))}))
    elif args.prompt:
        print(prompt(args.prompt, '<mensagem atual>'))
    elif args.schema:
        print(json.dumps(convert_to_openai_tool(BRAÇOS[args.schema], strict=True),
                         ensure_ascii=False, indent=2))
    else:
        print(json.dumps(resumir([json.loads(l) for l in args.resumir.read_text().splitlines()]),
                         ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
