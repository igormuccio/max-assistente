"""Controle de tentativas na fronteira da classificação de suficiência."""

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from ssl import SSLCertVerificationError
from time import monotonic, sleep
from uuid import uuid4

from httpx import InvalidURL, LocalProtocolError, TimeoutException, UnsupportedProtocol
from openai import APIConnectionError, APIStatusError, APITimeoutError

from configuracao_modelos import TIMEOUT_SUFICIENCIA_PADRAO
from verificacao_llm import FalhaSaidaSuficiencia, verificar_informacao_suficiente

logger = logging.getLogger('max.verificadores')


def _espera_indicada(headers):
    if 'retry-after-ms' in headers:
        return float(headers['retry-after-ms']) / 1000
    valor = headers.get('retry-after')
    if valor is None:
        return 0.0
    try:
        return float(valor)
    except ValueError:
        data = parsedate_to_datetime(valor)
        if data.tzinfo is None:
            data = data.replace(tzinfo=timezone.utc)
        return max(0.0, (data - datetime.now(timezone.utc)).total_seconds())


def _decidir_espera(codigo, headers, limite):
    if headers.get('x-should-retry', '').strip().lower() == 'false':
        return f'{codigo}_sem_retry', None
    try:
        espera = _espera_indicada(headers)
    except (ValueError, TypeError, OverflowError):
        return f'{codigo}_espera_invalida', None
    if not isfinite(espera) or not 0 <= espera <= limite:
        return f'{codigo}_espera_fora_do_limite', None
    return codigo, espera


def _classificar_falha(erro, limite_espera, headers_saida):
    """Retorna um código seguro e a espera em segundos, ou None se não pode repetir."""
    if isinstance(erro, FalhaSaidaSuficiencia):
        if not erro.recuperavel:
            return erro.codigo, None
        return _decidir_espera(erro.codigo, headers_saida, limite_espera)
    if isinstance(erro, (APITimeoutError, TimeoutException)):
        return 'timeout', 0.0
    if isinstance(erro, APIConnectionError):
        causa = erro.__cause__
        while causa is not None:
            if isinstance(causa, SSLCertVerificationError):
                return 'certificado_invalido', None
            if isinstance(causa, (InvalidURL, LocalProtocolError, UnsupportedProtocol)):
                return 'transporte_incompativel', None
            causa = causa.__cause__
        return 'conexao', 0.0
    if not isinstance(erro, APIStatusError):
        return 'falha_indeterminada', None

    status = erro.status_code
    if status == 429 and 'insufficient_quota' in (erro.code, erro.type):
        return 'quota_esgotada', None
    if status not in (408, 409, 429) and not 500 <= status < 600:
        return f'http_{status}', None
    return _decidir_espera(f'http_{status}', erro.response.headers, limite_espera)


def classificar_suficiencia(llm, pergunta, pendencia, **opcoes_contextuais):
    pendencia = tuple(pendencia)
    correlacao = uuid4().hex
    timeout = getattr(llm, 'request_timeout', None)
    limite_espera = timeout if isinstance(timeout, (int, float)) else TIMEOUT_SUFICIENCIA_PADRAO

    for tentativa in (1, 2):
        inicio = monotonic()
        uso = {}
        try:
            resultado = verificar_informacao_suficiente(llm, pergunta, pendencia, telemetria=uso, **opcoes_contextuais)
        except Exception as erro:
            codigo, espera = _classificar_falha(erro, limite_espera, uso.get('headers_retry', {}))
            repetir = tentativa == 1 and espera is not None
            evento = 'repetir' if repetir else 'transferir'
            resultado = None
        else:
            codigo, espera, repetir, evento = 'ok', None, False, 'classificado'
        entrada, saida = uso.get('input_tokens'), uso.get('output_tokens')
        logger.log(logging.INFO if evento == 'classificado' else logging.WARNING,
                   'suficiencia_tentativa id=%s tentativa=%d codigo=%s resultado=%s '
                   'latencia_ms=%.1f tokens_entrada=%s tokens_saida=%s espera_retry_s=%s',
                   correlacao, tentativa, codigo, evento, (monotonic() - inicio) * 1000,
                   entrada if type(entrada) is int else None,
                   saida if type(saida) is int else None,
                   espera if repetir else None)
        if not repetir:
            if resultado is None:
                logger.warning('transferencia id=%s motivo=suficiencia_falhou', correlacao)
            return resultado
        if espera:
            sleep(espera)
