"""Evidência auxiliar, separada da pontuação oficial V3."""
import re

from alternativa_a import Aspecto, Fato, evidenciar_texto
from rubrica_experimento_d import sinais as sinais_v2
from rubrica_suficiencia_v3 import avaliar_mensagem, identificar_pedidos, norm

MARCOS = {'postagem_existencia', 'postagem_marco'}
CONDICAO_POSTAGEM = re.compile(
    r'\b(?:se\s+(?:sim|ja\s+(?:foi|houve)|(?:a\s+)?postagem\s+(?:ja\s+)?foi)'
    r'|caso\s+(?:ja\s+)?(?:tenha|haja))\b'
)


def texto_postagem(texto):
    sinais = identificar_pedidos(norm(texto))
    condicao = CONDICAO_POSTAGEM.search(norm(texto))
    if condicao:
        # A rubrica original analisa cláusulas, mas não associa o “se sim” ao evento anterior.
        primeiro, depois = norm(texto)[:condicao.start()], norm(texto)[condicao.end():]
        prefixo = identificar_pedidos(primeiro)
        if 'postagem_existencia' in prefixo and re.search(r'\b(?:quando|data|quanto[s]?|dia)\b', depois):
            return Aspecto.CONDICIONAL
    aspectos = sinais & MARCOS
    if aspectos == {'postagem_existencia'}:
        return Aspecto.EXISTENCIA
    if aspectos == {'postagem_marco'}:
        return Aspecto.MARCO
    return None


def adequacao_ao_gabarito(mensagem, turno, meta):
    if mensagem is None:
        return None
    avaliadas = [
        avaliar_mensagem(mensagem, {'outro' if d == Fato.EXTRAVIO.value else d for d in alternativa}, turno)
        for alternativa in meta['fatos_aceitos'] if alternativa
    ]
    if any(coerente for coerente, _, _ in avaliadas):
        return True
    if not avaliadas or any(ambigua for _, _, ambigua in avaliadas):
        return None
    return False


def atributos(registro, turno, meta, saida=None):
    mensagem = registro.get('saida', {}).get('mensagem_esclarecimento')
    diagnostico = {k: None for k in ('fato_incorreto', 'aspecto_incorreto',
                                      'dependencia_incorreta', 'mensagem_incoerente')}
    if saida is None:
        if registro.get('saida'):
            texto = evidenciar_texto(mensagem)
            diagnostico['mensagem_sanitizada'] = texto
            diagnostico['evidencia_textual'] = 'disponivel' if texto is not None else 'ausente_ou_omitida'
            diagnostico['mensagem_adequada_ao_requisito_esperado'] = adequacao_ao_gabarito(mensagem, turno, meta)
            categorias = set(registro['saida']['dados_faltantes'])
            comparaveis = categorias.copy()
            rotulo = registro['saida'].get('descricao_outro')
            sinais_rotulo = sinais_v2(norm(rotulo))
            if 'outro' in categorias and sinais_rotulo == {'postagem'} and meta['aspectos_postagem_aceitos']:
                categorias = categorias - {'outro'} | {'confirmacao_postagem'}
                comparaveis = categorias
            elif 'outro' in categorias and sinais_rotulo == {'confirmacao_transportadora'}:
                comparaveis = categorias - {'outro'} | {'confirmacao_formal_extravio'}
            diagnostico['fato_incorreto'] = comparaveis not in [set(a) for a in meta['fatos_aceitos']]
            if mensagem is not None:
                coerente, _, ambigua = avaliar_mensagem(mensagem, categorias, turno)
                diagnostico['mensagem_incoerente'] = None if ambigua else not coerente
        return diagnostico

    mensagem = saida.mensagem_esclarecimento
    texto = evidenciar_texto(mensagem)
    diagnostico.update(mensagem_sanitizada=texto,
                        evidencia_textual='disponivel' if texto is not None else 'ausente_ou_omitida')
    diagnostico['mensagem_adequada_ao_requisito_esperado'] = adequacao_ao_gabarito(mensagem, turno, meta)
    requisitos = saida.requisitos
    fatos = {r.fato.value for r in requisitos}
    diagnostico['fato_incorreto'] = fatos not in [set(a) for a in meta['fatos_aceitos']]
    diagnostico['requisitos'] = [
        {'fato': r.fato.value, 'aspecto': r.aspecto.value if r.aspecto else None,
         'rotulo_outro': evidenciar_texto(r.rotulo_outro)} for r in requisitos
    ]
    if mensagem is None:
        return diagnostico
    postagem = next((r for r in requisitos if r.fato is Fato.POSTAGEM), None)
    dados = {'outro' if fato == Fato.EXTRAVIO.value else fato for fato in fatos}
    coerente, _, ambigua = avaliar_mensagem(mensagem, dados, turno)
    diagnostico['mensagem_incoerente'] = None if ambigua else not coerente
    if postagem:
        aspecto_textual = texto_postagem(mensagem)
        aceitos = meta['aspectos_postagem_aceitos']
        if aceitos:
            diagnostico['aspecto_incorreto'] = postagem.aspecto.value not in aceitos
            diagnostico['dependencia_incorreta'] = (
                postagem.aspecto is Aspecto.CONDICIONAL and Aspecto.CONDICIONAL.value not in aceitos
            )
        if aspecto_textual is not None:
            divergencia = (postagem.aspecto is Aspecto.CONDICIONAL) != (aspecto_textual is Aspecto.CONDICIONAL)
            diagnostico['dependencia_incorreta'] = divergencia or bool(diagnostico['dependencia_incorreta'])
            if aspecto_textual is not postagem.aspecto:
                diagnostico['mensagem_incoerente'] = True
        diagnostico['aspecto_detectado_na_mensagem'] = aspecto_textual.value if aspecto_textual else None
    return diagnostico
