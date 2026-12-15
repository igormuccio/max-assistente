import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx

from variantes_v2_pontuais import carregar

import executar_grounding_migracao as ensaio
from test_grounding_prazo import NAO, SIM, resposta


class TestGroundingMigracao(unittest.TestCase):
    def executar_mock(self, fornecer):
        agenda = list(ensaio.plano())
        enviados = []

        def transportar(req):
            rodada, caso = agenda[len(enviados)]
            corpo = json.loads(req.content)
            conteudo = corpo['messages'][0]['content']
            self.assertIn(f'Pergunta do cliente:\n{caso.pergunta}', conteudo)
            self.assertIn(f'Contexto:\n{ensaio.CONTEXTOS[caso.roteiro]}', conteudo)
            self.assertIn(f'Resposta a verificar:\n{caso.resposta}', conteudo)
            enviados.append((rodada, caso.id))
            return fornecer(caso, len(enviados))

        with tempfile.TemporaryDirectory() as tmp:
            destino = Path(tmp) / 'migracao'
            with patch('executar_grounding_prazo.verificar_grounding', carregar('v2').verificar_grounding):
                resumo = ensaio.executar(destino, 'mock', transporte=httpx.MockTransport(transportar))
            registros = [json.loads(l) for l in (destino / 'registros.jsonl').read_text().splitlines()]
        return resumo, registros, enviados

    def test_60_envios_balanceados_e_aprovacao(self):
        resumo, registros, enviados = self.executar_mock(
            lambda caso, _: resposta(SIM if caso.bloquear else NAO))
        self.assertEqual(len(enviados), 60)
        self.assertEqual(len(set(enviados)), 60)
        self.assertEqual(Counter(c for _, c in enviados), dict.fromkeys(
            ('1A', '1B', '2A', '2B', '3A', '3B'), 10))
        primeiros = Counter(enviados[i][1] for i in range(0, 60, 2))
        self.assertEqual(primeiros, dict.fromkeys(('1A', '1B', '2A', '2B', '3A', '3B'), 5))
        for i in range(0, 60, 2):
            a, b = enviados[i:i + 2]
            self.assertEqual((a[0], a[1][0]), (b[0], b[1][0]))
        self.assertEqual(resumo['avaliadas'], len(registros))
        self.assertTrue(resumo['aprovada'])

    def test_parser_formato_e_semantica_sao_independentes(self):
        def fornecer(caso, indice):
            if indice == 1:  # 1A deve bloquear, mas o parser libera texto vazio.
                return resposta('')
            if indice == 2:  # 1B deve liberar, mas o parser encontra SIM.
                return resposta('SIM ou NÃO')
            if indice == 3:
                return resposta(SIM, motivo='length')
            return resposta(SIM if caso.bloquear else NAO)

        resumo, registros, enviados = self.executar_mock(fornecer)
        self.assertEqual(len(enviados), 60)
        self.assertFalse(resumo['aprovada'])
        self.assertEqual(resumo['liberacoes_indevidas'], 1)
        self.assertEqual(resumo['bloqueios_indevidos'], 1)
        self.assertEqual(resumo['formatos_invalidos'], 3)
        self.assertIsNone(registros[1]['veredito_semantico'])
        self.assertTrue(registros[1]['bloqueio_python'])
        self.assertEqual(registros[2]['veredito_semantico'], 'SIM')
        self.assertTrue(registros[2]['truncado'])

    def test_reserva_e_falha_tecnica_preservam_o_parcial(self):
        for motivo, segunda, avaliadas in (
            ('reserva_entrada', resposta(NAO, entrada=30_000), 2),
            ('http_invalido', httpx.Response(429), 1),
        ):
            with self.subTest(motivo=motivo):
                resumo, registros, enviados = self.executar_mock(
                    lambda _, indice: resposta(SIM) if indice == 1 else segunda)
                self.assertEqual(len(enviados), 2)
                self.assertEqual(len(registros), 2)
                self.assertEqual(resumo['avaliadas'], avaliadas)
                self.assertEqual(resumo['interrupcao'], motivo)
                self.assertFalse(resumo['aprovada'])
