"""Roteamento experimental de entrada para B."""
import asyncio
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import monotonic

from transferencia_independente import _classificar, _ler_argumentos, _mensagens, logger


@dataclass(frozen=True)
class DecisaoEntrada:
    acao: str
    mensagem_saudacao: str | None


@lru_cache(maxsize=1)
def _artefatos():
    raiz = Path(__file__).resolve().parents[1] / 'prompts'
    prompt = (raiz / 'classificador_entrada.txt').read_text(encoding='utf-8')
    config = json.loads((raiz / 'classificador_entrada.json').read_text(encoding='utf-8'))
    return prompt, config


def _payload(pergunta, anterior):
    prompt, config = _artefatos()
    return dict(config, messages=_mensagens(prompt, pergunta, anterior))


def _ler_decisao(resposta, modelo):
    campos, codigo = _ler_argumentos(resposta, modelo)
    if campos is None:
        return None, codigo
    if campos.keys() != {'acao', 'mensagem_saudacao'}:
        return None, 'argumentos_invalidos'
    acao, mensagem = campos['acao'], campos['mensagem_saudacao']
    if acao == 'saudacao' and isinstance(mensagem, str) and mensagem.strip():
        return DecisaoEntrada(acao, mensagem.strip()), 'ok'
    if acao in ('transferir', 'prosseguir') and mensagem is None:
        return DecisaoEntrada(acao, None), 'ok'
    return None, 'acao_e_mensagem_incoerentes'


def classificar_entrada(pergunta, anterior):
    inicio = monotonic()
    try:
        return asyncio.run(_classificar(_payload(pergunta, anterior), inicio, ler_veredito=_ler_decisao))
    except Exception as erro:
        logger.warning('classificador_entrada resultado=falha_operacional tipo=%s', type(erro).__name__)
        return None
