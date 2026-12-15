"""Contabilidade Decimal do segmento experimental, com o observador SSE existente."""

import json
from decimal import Decimal
from functools import partial
from time import monotonic

from executar_bateria_transferencia_integrada import Medidor, base
from transporte_retry_embeddings import MedidorProvisionado, PROVISAO_INICIAL, RESERVA

CUSTO_INICIAL = Decimal('0.01127262')
TARIFA_ENTRADA = Decimal('0.00000010')
TARIFA_CACHE = Decimal('0.00000001')
TARIFA_SAIDA = Decimal('0.00000050')


class MedidorDecimal(MedidorProvisionado):
    def __init__(self, destino, *, limite_chat):
        Medidor.__init__(self, destino)
        self.usd = CUSTO_INICIAL
        self.provisao_pendente = PROVISAO_INICIAL
        self.contagens.update(chat=86, embeddings=86)
        self.desconhecidos = 2
        self.limite_chat = limite_chat

    def enviar(self, req):
        if self.parada or self.em_voo is not None or (self.destino / 'INTERROMPER').exists():
            return Medidor.enviar(self, req)
        provisao = self._provisao(req)
        if self.usd + self.provisao_pendente + provisao > RESERVA:
            self._encerrar('reserva_com_provisoes')
        contexto = self.contexto
        self.contexto = dict(contexto, provisao_usd=str(provisao), retry_de=req.extensions.get('retry_de'))
        try:
            Medidor.enviar(self, req)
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
            elif custo > reservado:
                self.parada = self.parada or 'uso_acima_da_provisao'
            registro = dict(registro, custo_usd=None if custo is None else str(custo),
                            provisao_pendente_usd=str(self.provisao_pendente))
        Medidor.salvar(self, nome, registro)


def receber_decimal(medidor, resp):
    """Mantém a interpretação de bytes do medidor congelado e calcula pelo uso inteiro."""
    registro = resp.request.extensions['max_registro']

    def concluir(dados, falha_leitura=False):
        uso, escolhas, fim_sse = None, [], False
        sse = 'text/event-stream' in resp.headers.get('content-type', '').lower()
        falha = 'falha_leitura_resposta' if falha_leitura else None

        def coletar(evento):
            nonlocal uso
            opcoes = evento.get('choices')
            if opcoes is not None and not isinstance(opcoes, list):
                raise ValueError
            escolhas.extend(opcoes or [])
            if evento.get('usage') is not None:
                uso = evento['usage']

        try:
            if sse:
                for evento in base.eventos_sse(dados):
                    if evento == b'[DONE]':
                        fim_sse = True
                        break
                    coletar(json.loads(evento))
            elif dados:
                coletar(json.loads(dados))
        except (ValueError, AttributeError):
            falha = falha or 'instrumentacao_resposta'
        if sse and not fim_sse:
            falha = falha or 'stream_incompleto'
        if falha:
            medidor.parada = medidor.parada or falha

        uso_valido = uso if isinstance(uso, dict) else {}
        entrada = uso_valido.get('prompt_tokens')
        chat = registro['tipo'] == 'chat'
        saida = uso_valido.get('completion_tokens', None if chat else 0)
        entrada_detalhes = uso_valido.get('prompt_tokens_details')
        saida_detalhes = uso_valido.get('completion_tokens_details')
        cache = entrada_detalhes.get('cached_tokens') if isinstance(entrada_detalhes, dict) else None
        raciocinio = saida_detalhes.get('reasoning_tokens') if isinstance(saida_detalhes, dict) else None
        custo = None
        if type(entrada) is int and entrada >= 0 and type(saida) is int and saida >= 0:
            descontados = cache if chat and type(cache) is int and 0 <= cache <= entrada else 0
            custo = (entrada - descontados) * TARIFA_ENTRADA + descontados * TARIFA_CACHE + saida * TARIFA_SAIDA
            medidor.usd += custo
            if medidor.usd >= RESERVA:
                medidor.parada = medidor.parada or 'reserva_observacional'
        elif resp.is_success:
            falha = falha or ('uso_ausente' if uso is None else 'uso_invalido')
            medidor.parada = medidor.parada or falha
        if escolhas and chat:
            medidor.salvar('trilha.jsonl', dict(
                {k: v for k, v in registro.items() if k in ('roteiro', 'repeticao', 'turno', 'etapa')},
                saida_modelo=escolhas))
        medidor.salvar('respostas.jsonl', dict(registro, http=resp.status_code, entrada=entrada,
                        saida=saida, cache=cache, raciocinio=raciocinio, custo_usd=custo,
                        falha_telemetria=falha, latencia_ms=(monotonic()-registro['inicio'])*1000))

    if resp.is_stream_consumed:
        concluir(resp.content)
    else:
        resp.stream = base.FluxoMedido(resp.stream, concluir)


def _serializar_decimal(valor):
    if isinstance(valor, Decimal):
        return str(valor)
    raise TypeError(type(valor).__name__)


dumps_decimal = partial(json.dumps, default=_serializar_decimal)
