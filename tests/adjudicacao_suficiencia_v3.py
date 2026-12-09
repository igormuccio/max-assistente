"""Adjudicação cega por fatos da mensagem, com regras congeladas."""
from verificacao_llm import _descricao_outro_para_log
from rubrica_suficiencia_v3 import conferir_pedidos

CAMPOS = frozenset({
    'tipo_destino', 'regiao', 'pais_destino', 'compra', 'modalidade',
    'postagem_existencia', 'postagem_marco', 'confirmacao_transportadora', 'dado_impertinente',
})
ROTAS = {'nacional', 'internacional'}


def ficha(id_cego, turno, mensagem):
    texto = _descricao_outro_para_log(mensagem or '')
    for rotulo, nome in (('confirmacao_postagem', 'confirmação de postagem'),
                         ('tempo_desde_pedido', 'tempo desde o pedido')):
        texto = texto.replace(rotulo, nome)
    return {'id': id_cego, 'pergunta': turno['pergunta'], 'pendencia': turno['pendencia'],
            'mensagem': texto[:500] if len(texto) <= 500 else None}


def fatos(valor):
    if not isinstance(valor, dict) or set(valor) != {
            'imediatos', 'condicionais', 'rota_explicita', 'contexto_internacional', 'indecifravel'}:
        raise ValueError('Formato de adjudicação inválido')
    condicionais = valor['condicionais']
    if not isinstance(condicionais, dict) or set(condicionais) - ROTAS:
        raise ValueError('Condição inválida')
    for categorias in [valor['imediatos'], *condicionais.values()]:
        if not isinstance(categorias, list) or any(type(d) is not str or d not in CAMPOS for d in categorias):
            raise ValueError('Categoria de adjudicação inválida')
    for flag in ('rota_explicita', 'contexto_internacional', 'indecifravel'):
        if type(valor[flag]) is not bool:
            raise ValueError('Indicador de adjudicação inválido')
    return dict(valor, imediatos=sorted(set(valor['imediatos'])),
                condicionais={r: sorted(set(v)) for r, v in condicionais.items() if v})


def consenso(pareceres):
    if not 2 <= len(pareceres) <= 3:
        raise ValueError('São necessários dois pareceres, ou três em caso de divergência')
    normalizados = [fatos(parecer) for parecer in pareceres]
    for i, valor in enumerate(normalizados):
        if valor in normalizados[i+1:]:
            return valor
    raise ValueError('Sem consenso cego')


def pontuar_fatos(parecer, dados, turno):
    condicionais = parecer['condicionais']
    extras = {item for lista in condicionais.values() for item in lista}
    indevida = parecer['indecifravel'] or bool(condicionais and 'tipo_destino' not in dados)
    indevida |= any(set(lista) - set(turno.get('antecipacoes', {}).get(rota, []))
                    for rota, lista in condicionais.items())
    return conferir_pedidos(set(parecer['imediatos']), extras, dados, turno, indevida,
                            rota_explicita=parecer['rota_explicita'])
