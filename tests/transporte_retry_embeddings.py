"""Política experimental do medidor, independente do pipeline do Max."""

from contextlib import closing
import json
from decimal import Decimal
from math import ceil
from time import sleep

import httpx

import executar_bateria_transferencia_integrada as integrado
from suficiencia_operacional import _decidir_espera

PROVISAO_INICIAL = Decimal('0.01761270')
CUSTO_INICIAL = Decimal('0.01096772')
RESERVA = Decimal('0.25')
TARIFA_EMBEDDINGS = Decimal('0.00000010')
TARIFA_LUNA_SAIDA = Decimal('0.00000050')


def provisao_luna(payload, encoding):
    if payload.get('model') != 'gpt-6-luna':
        return None
    entrada = len(encoding.encode_ordinary(json.dumps(payload, ensure_ascii=False, separators=(',', ':'))))
    entrada_provisionada = 1024 * ceil(1.5 * entrada / 1024)
    saida = payload.get('max_completion_tokens', payload.get('max_tokens', 32768))
    if type(saida) is not int or saida <= 0:
        return None
    return entrada_provisionada * TARIFA_EMBEDDINGS + saida * TARIFA_LUNA_SAIDA


class MedidorProvisionado(integrado.Medidor):
    def __init__(self, destino, *, limite_chat=None):
        super().__init__(destino)
        self.usd = float(CUSTO_INICIAL)
        self.provisao_pendente = PROVISAO_INICIAL
        self.contagens.update(chat=86, embeddings=85)
        self.desconhecidos = 2
        self.limite_chat = limite_chat

    def _encerrar(self, codigo):
        self.parada = self.parada or codigo
        raise integrado.InterromperColeta(self.parada)

    def _provisao(self, req):
        if req.url.path == '/v1/embeddings':
            dados = json.loads(req.content).get('input')
            if not isinstance(dados, list) or not dados:
                self._encerrar('limite_embeddings_indeterminado')
            lote = [dados] if type(dados[0]) is int else dados
            if not all(isinstance(texto, list) and 0 < len(texto) <= 8191
                       and all(type(token) is int and token >= 0 for token in texto)
                       for texto in lote):
                self._encerrar('limite_embeddings_indeterminado')
            return sum(map(len, lote)) * TARIFA_EMBEDDINGS
        if req.url.path == '/v1/chat/completions' and self.limite_chat is not None:
            valor = self.limite_chat(json.loads(req.content))
            if isinstance(valor, Decimal) and valor.is_finite() and valor > 0:
                return valor
        self._encerrar('limite_financeiro_indeterminado')

    def enviar(self, req):
        if self.parada or self.em_voo is not None or (self.destino / 'INTERROMPER').exists():
            return super().enviar(req)
        provisao = self._provisao(req)
        confirmado = Decimal(str(round(self.usd, 12)))
        if confirmado + self.provisao_pendente + provisao > RESERVA:
            self._encerrar('reserva_com_provisoes')
        req.extensions['provisao_usd'] = str(provisao)
        contexto = self.contexto
        self.contexto = dict(contexto, provisao_usd=str(provisao),
                             retry_de=req.extensions.get('retry_de'))
        try:
            super().enviar(req)
        finally:
            self.contexto = contexto

    def salvar(self, nome, registro):
        if nome == 'respostas.jsonl':
            reservado = Decimal(registro['provisao_usd'])
            custo = registro.get('custo_usd')
            if custo is None:
                self.provisao_pendente += reservado
                if not (registro['tipo'] == 'embeddings' and registro.get('http') == 503):
                    self.parada = self.parada or 'novo_consumo_desconhecido'
            elif Decimal(str(custo)) > reservado:
                self.parada = self.parada or 'uso_acima_da_provisao'
            registro = dict(registro, provisao_pendente_usd=str(self.provisao_pendente))
        super().salvar(nome, registro)


def enviar_com_retry_503(medidor, enviar, req, *, esperar=sleep, limite_espera=2.0):
    """Usado após a admissão inicial. A resposta final segue aos hooks existentes."""
    if req.url.path != '/v1/embeddings':
        return enviar(req)
    for tentativa in (1, 2):
        resposta = enviar(req)
        if resposta.status_code != 503:
            return resposta
        with closing(resposta):
            resposta.read()
            try:
                corpo = resposta.json()
            except ValueError:
                corpo = {}
            uso = corpo.get('usage') if isinstance(corpo, dict) else None
            # O status HTTP é suficiente para identificar o erro. Só propagar uso
            # para o observador neste caminho, sem entregar corpo ou vetor ao Max.
            registro = req.extensions['max_registro']
            registro.update(modelo_solicitado=registro['modelo'], modelo_retornado=None)
            erro = httpx.Response(503, request=req, json={'usage': uso})
            integrado.base.Coleta.receber(medidor, erro)
        if tentativa == 2:
            medidor._encerrar('http_503_persistente')
        if medidor.parada:
            medidor._encerrar(medidor.parada)
        codigo, atraso = _decidir_espera('http_503', resposta.headers, limite_espera)
        if atraso is None:
            medidor._encerrar(codigo)
        if atraso:
            esperar(atraso)
        req.extensions['retry_de'] = registro['envio']
        medidor.enviar(req)


def transporte_medido(medidor, enviar):
    """Liga o retry ao paginador de envios sem duplicar hooks de resposta."""
    def transportar(req):
        try:
            return enviar_com_retry_503(medidor, enviar, req)
        except BaseException as erro:
            medidor.falha_sem_resposta(erro)
            raise
    return httpx.MockTransport(transportar)
