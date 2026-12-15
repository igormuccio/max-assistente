"""Fronteiras monetárias com a resposta histórica de 3.049 tokens."""
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import httpx

from executar_bateria_transferencia_integrada import InterromperColeta, base
from medidor_transferencia_decimal import MedidorDecimal, receber_decimal
from transporte_retry_embeddings import transporte_medido


class TestMedidorDecimal(unittest.TestCase):
    def verificar(self, tokens, *, embedding=3049, http_status=200):
        with tempfile.TemporaryDirectory() as tmp:
            m = MedidorDecimal(Path(tmp), limite_chat=lambda _: Decimal('0.01'))
            m.contexto = dict(braco='A', etapa='inicializacao')
            def responder(req):
                return httpx.Response(http_status, json={
                    'model': 'text-embedding-ada-002-v2',
                    'usage': {'prompt_tokens': tokens},
                    'data': [{'index': 0, 'embedding': [0.] * 1536}],
                })
            with (patch.object(base, 'LIMITES', {'chat':850,'embeddings':650}),
                  patch.object(base.Coleta, 'receber', receber_decimal),
                  httpx.Client(transport=transporte_medido(m, responder),
                               event_hooks={'request':[m.enviar], 'response':[m.receber]}) as http):
                try:
                    http.post('https://api.openai.com/v1/embeddings',
                              json={'model':'text-embedding-ada-002','input':[list(range(embedding))]})
                except (base.Parada, InterromperColeta):
                    pass
            r, = (json.loads(l) for l in (Path(tmp)/'respostas.jsonl').read_text().splitlines())
            self.assertEqual(m.provisao_pendente, Decimal('0.01761270'))
            self.assertEqual(m.desconhecidos, 2)
            self.assertEqual(m.contagens, {'chat':86,'embeddings':87})
            self.assertEqual(m.usd, Decimal('0.01127262') + tokens * Decimal('0.00000010'))
            self.assertEqual(Decimal(r['custo_usd']), tokens * Decimal('0.00000010'))
            return m.parada

    def test_custo_igual_a_provisao_historica(self):
        self.assertIsNone(self.verificar(3049))

    def test_custo_inferior(self):
        self.assertIsNone(self.verificar(3048))

    def test_custo_um_token_superior(self):
        self.assertEqual(self.verificar(3050), 'uso_acima_da_provisao')

    def test_reserva_e_limites_cumulativos(self):
        for motivo in ('reserva_com_provisoes','limite_transporte'):
            with self.subTest(motivo=motivo), tempfile.TemporaryDirectory() as tmp:
                m = MedidorDecimal(Path(tmp), limite_chat=lambda _: Decimal('0.01'))
                if motivo == 'reserva_com_provisoes':
                    m.usd = Decimal('0.23')
                else:
                    m.contagens['chat'] = 850
                with patch.object(base, 'LIMITES', {'chat':850,'embeddings':650}):
                    with self.assertRaisesRegex(InterromperColeta, motivo):
                        m.enviar(httpx.Request('POST','https://api.openai.com/v1/chat/completions',
                            json={'model':'gpt-6-luna','messages':[]}))
                self.assertFalse((Path(tmp)/'envios.jsonl').exists())
