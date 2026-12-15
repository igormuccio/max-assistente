"""Classificação de transferência exclusiva dos braços experimentais de B."""

import asyncio
import json
import logging
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
from openai import AsyncOpenAI
from sqlalchemy import select

from db.models import Conversa, Mensagem
from suficiencia_operacional import _classificar_falha

logger = logging.getLogger('max.verificadores')
ORCAMENTO_SEGUNDOS = 10
CAMPO = 'solicita_atendimento_humano'


@lru_cache(maxsize=1)
def _artefatos():
    raiz = Path(__file__).resolve().parents[1] / 'prompts'
    arquivos = {
        'txt': '4496ebe901a0d4981ab1d942cea1ac1f765c854a7e3a2ca78e00b498cc24f0de',
        'json': '824ddb7f7c7e299f052e3437f10bf8921036284e3938f42963be30e428e7d611',
    }
    dados = {}
    for extensao, esperado in arquivos.items():
        bruto = (raiz / f'transferencia_independente.{extensao}').read_bytes()
        if sha256(bruto).hexdigest() != esperado:
            raise ValueError('Artefato congelado incompatível')
        dados[extensao] = bruto.decode('utf-8')
    return dados['txt'], json.loads(dados['json'])


def ler_fala_anterior(sessao, conversa_id, cliente_id):
    consulta = (
        select(Mensagem.remetente, Mensagem.conteudo)
        .join(Conversa, Mensagem.conversa_id == Conversa.id)
        .where(Conversa.id == conversa_id, Conversa.cliente_id == cliente_id,
               Mensagem.remetente.in_(('cliente', 'max')))
        .order_by(Mensagem.enviada_em.desc(), Mensagem.id.desc())
        .limit(1)
    )
    return sessao.execute(consulta).one_or_none()


def _mensagens(prompt, pergunta, anterior):
    if anterior is not None:
        remetente, texto = anterior
        autor = {'cliente': 'Cliente', 'max': 'Assistente'}[remetente]
        pergunta = f'{autor} (fala imediatamente anterior): {texto}\nCliente (mensagem atual): {pergunta}'
    return [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': pergunta}]


def _payload(pergunta, anterior):
    prompt, config = _artefatos()
    return dict(config, messages=_mensagens(prompt, pergunta, anterior))


def _ler_argumentos(resposta, modelo):
    if resposta.model != modelo:
        return None, 'modelo_incompativel'
    if len(resposta.choices) != 1:
        return None, 'escolhas_invalidas'
    escolha, = resposta.choices
    if escolha.message.refusal:
        return None, 'recusa'
    if escolha.finish_reason != 'tool_calls':
        return None, 'termino_invalido'
    chamadas = escolha.message.tool_calls or ()
    if len(chamadas) != 1:
        return None, 'chamadas_invalidas'
    chamada, = chamadas
    if chamada.type != 'function' or chamada.function.name != 'classificar':
        return None, 'funcao_invalida'
    try:
        pares = json.loads(chamada.function.arguments, object_pairs_hook=list)
    except (ValueError, TypeError, RecursionError):
        return None, 'argumentos_invalidos'
    if not isinstance(pares, list) or not all(isinstance(par, tuple) for par in pares):
        return None, 'argumentos_invalidos'
    campos = dict(pares)
    if len(campos) != len(pares):
        return None, 'argumentos_invalidos'
    return campos, 'ok'


def _ler_veredito(resposta, modelo):
    campos, codigo = _ler_argumentos(resposta, modelo)
    if campos is None:
        return None, codigo
    if campos.keys() != {CAMPO} or type(campos[CAMPO]) is not bool:
        return None, 'argumentos_invalidos'
    return campos[CAMPO], 'ok'


def _contador(objeto, campo):
    valor = getattr(objeto, campo, None)
    return valor if type(valor) is int and valor >= 0 else None


async def _classificar(payload, inicio, *, transporte=None, ler_veredito=_ler_veredito):
    correlacao = uuid4().hex
    restante = ORCAMENTO_SEGUNDOS - (monotonic() - inicio)
    if restante <= 0:
        logger.warning('intencao_transferencia id=%s resultado=prazo_esgotado', correlacao)
        return None
    try:
        async with asyncio.timeout(restante):
            async with httpx.AsyncClient(transport=transporte, follow_redirects=False) as http:
                async with AsyncOpenAI(
                    api_key=os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY'),
                    base_url='https://api.openai.com/v1', max_retries=0, http_client=http,
                ) as cliente:
                    for tentativa in (1, 2):
                        inicio_tentativa = monotonic()
                        saldo = ORCAMENTO_SEGUNDOS - (inicio_tentativa - inicio)
                        if saldo <= 0:
                            break
                        resposta = None
                        veredito = None
                        logger.info('intencao_transferencia id=%s tentativa=%d resultado=inicio',
                                    correlacao, tentativa)
                        try:
                            resposta = await cliente.chat.completions.create(**payload, timeout=saldo)
                        except Exception as erro:
                            saldo = ORCAMENTO_SEGUNDOS - (monotonic() - inicio)
                            codigo, espera = _classificar_falha(erro, saldo, {})
                        else:
                            veredito, codigo = ler_veredito(resposta, payload['model'])
                            espera = None
                        uso = getattr(resposta, 'usage', None)
                        repetir = tentativa == 1 and espera is not None and espera < saldo
                        logger.info(
                            'intencao_transferencia id=%s tentativa=%d codigo=%s repetir=%s confirmacao=%s '
                            'latencia_ms=%.1f tokens_entrada=%s tokens_saida=%s cache=%s',
                            correlacao, tentativa, codigo, repetir, getattr(veredito, 'acao', veredito),
                            (monotonic() - inicio_tentativa) * 1000,
                            _contador(uso, 'prompt_tokens'), _contador(uso, 'completion_tokens'),
                            _contador(getattr(uso, 'prompt_tokens_details', None), 'cached_tokens'),
                        )
                        if not repetir:
                            if resposta is not None and monotonic() - inicio < ORCAMENTO_SEGUNDOS:
                                return veredito
                            return None
                        await asyncio.sleep(espera)
    except TimeoutError:
        logger.warning('intencao_transferencia id=%s resultado=prazo_esgotado', correlacao)
    return None


def classificar_transferencia(pergunta, anterior):
    inicio = monotonic()
    try:
        return asyncio.run(_classificar(_payload(pergunta, anterior), inicio))
    except Exception as erro:
        logger.warning('intencao_transferencia resultado=falha_operacional tipo=%s', type(erro).__name__)
        return None
