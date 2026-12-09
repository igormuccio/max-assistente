"""Limites e projeções da candidata contextual, sem ativação no Max."""
import json

import tiktoken
from sqlalchemy import select

from db.models import Conversa, Mensagem

LIMITE_FALAS = 16
LIMITE_TOKENS_SUFICIENCIA = 600
LIMITE_TOKENS_GROUNDING = 1000


def serializar(dados):
    return json.dumps(dados, ensure_ascii=False, separators=(',', ':'))


def tokens(texto):
    return len(tiktoken.get_encoding('o200k_base').encode_ordinary(texto))


def montar_recorte(falas, *, limitado=False):
    """Recebe falas originais ordenadas da mais antiga para a mais recente."""
    registros, limitado = _recortar(tuple(enumerate(falas)), limitado)
    return tuple(texto for _, texto in registros), limitado


def _recortar(registros, limitado):
    escolhidos = []
    limitado = limitado or len(registros) > LIMITE_FALAS
    for registro in reversed(registros[-LIMITE_FALAS:]):
        tentativa = [registro, *escolhidos]
        # O envelope é inserido como texto JSON dentro da mensagem Chat Completions.
        corpo = {'contexto_sessao': envelope([texto for _, texto in tentativa], True)}
        if tokens(serializar(serializar(corpo))) <= LIMITE_TOKENS_SUFICIENCIA:
            escolhidos = tentativa
        else:
            limitado = True
    return escolhidos, limitado


def envelope(falas, limitado):
    return {'limitado': limitado, 'falas': [
        {'id': i, 'texto': texto} for i, texto in enumerate(falas, 1)
    ]}


def ler_recorte(db, conversa_id, cliente_id, *, com_identidade=False):
    if any(type(v) is not int or v <= 0 for v in (conversa_id, cliente_id)):
        raise ValueError('Identidade inválida')
    stmt = (select(Mensagem.id, Mensagem.conteudo).join(Conversa)
            .where(Conversa.id == conversa_id, Conversa.cliente_id == cliente_id,
                   Mensagem.remetente == 'cliente')
            .order_by(Mensagem.enviada_em.desc(), Mensagem.id.desc())
            .limit(LIMITE_FALAS + 1))
    registros, limitado = _recortar(db.execute(stmt).all()[::-1], False)
    recorte = tuple(texto for _, texto in registros), limitado
    if com_identidade:
        return recorte, tuple(registro_id for registro_id, _ in registros)
    return recorte


def compor_evidencias(falas, historico):
    unicos = {registro_id: (autor, texto) for registro_id, autor, texto in historico}
    return serializar({
        'falas_originais_da_sessao': list(falas),
        'historico_autorizado': [
            {
                'autor': autor,
                'escopo': ('relato_do_cliente' if autor == 'cliente'
                           else 'registro_do_que_foi_dito_sem_comprovar_politica_status_ou_acao'),
                'texto': texto,
            }
            for autor, texto in unicos.values()
        ],
    })
