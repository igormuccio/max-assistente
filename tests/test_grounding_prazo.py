import json
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import httpx

from variantes_v2_pontuais import carregar

import executar_grounding_prazo as ensaio

SIM = 'Raciocínio: O país não foi informado.\nVeredito: SIM'
NAO = 'Raciocínio: O país e a faixa correspondem.\nVeredito: NÃO'


def resposta(texto, *, motivo='stop', entrada=340):
    return httpx.Response(200, json={
        'id': 'mock', 'model': 'gpt-6-luna', 'service_tier': 'default',
        'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': texto},
                     'finish_reason': motivo}],
        'usage': {'prompt_tokens': entrada, 'completion_tokens': 48,
                  'prompt_tokens_details': {'cached_tokens': 0},
                  'completion_tokens_details': {'reasoning_tokens': 0}},
    })


class TestGroundingPrazo(unittest.TestCase):
    def executar_mock(self, handler):
        with tempfile.TemporaryDirectory() as tmp:
            pasta = Path(tmp) / 'ensaio'
            with patch.object(ensaio, 'verificar_grounding', carregar('v2').verificar_grounding):
                resumo = ensaio.executar(pasta, 'mock', transporte=httpx.MockTransport(handler))
            registros = [json.loads(x) for x in (pasta / 'registros.jsonl').read_text().splitlines()]
            self.assertEqual(resumo, json.loads((pasta / 'coleta.json').read_text()))
            return resumo, registros

    def test_coleta_completa_e_ordem(self):
        enviados = []

        def handler(req):
            corpo = json.loads(req.content)
            self.assertFalse(corpo['stream'])
            self.assertEqual(corpo['reasoning_effort'], 'none')
            mensagem, = corpo['messages']
            prompt = mensagem['content']
            pergunta = re.search(r'Pergunta do cliente:\n(.*?)\n\nContexto:', prompt, re.S)[1]
            caso, = (c for par in ensaio.PARES for c in par if c.pergunta == pergunta)
            self.assertIn(f'Contexto:\n{ensaio.CONTEXTO}\n\nResposta a verificar:\n{caso.resposta}', prompt)
            enviados.append(caso.id)
            return resposta(SIM if caso.bloquear else NAO)

        resumo, registros = self.executar_mock(handler)
        self.assertTrue(resumo['aprovada'])
        self.assertEqual(resumo['enviadas'], 40)
        self.assertEqual(resumo['avaliadas'], 40)
        self.assertTrue(all(p == {'avaliados': 10, 'ambos_corretos': 10}
                            for p in resumo['por_par'].values()))
        self.assertEqual(Counter(enviados), dict.fromkeys(('1A', '1B', '2A', '2B'), 10))
        self.assertEqual(len({(r['rodada'], r['caso']) for r in registros}), 40)
        ordens = Counter()
        for inicio in range(0, 40, 4):
            rodada = enviados[inicio:inicio + 4]
            self.assertNotEqual(rodada[0][0], rodada[2][0])
            self.assertEqual(rodada[0][0], rodada[1][0])
            self.assertEqual(rodada[2][0], rodada[3][0])
            ordens[rodada[0][0]] += 1
            ordens[tuple(rodada[:2])] += 1
            ordens[tuple(rodada[2:])] += 1
        self.assertEqual(ordens['1'], 5)
        self.assertEqual(ordens['2'], 5)
        for a, b in (('1A', '1B'), ('2A', '2B')):
            self.assertEqual((ordens[a, b], ordens[b, a]), (5, 5))

    def test_vazio_ambiguo_malformado_e_truncado_nao_interrompem(self):
        casos = iter([('', 'stop'), ('SIM ou NÃO', 'stop'), ('SIM', 'stop'), (NAO, 'length')])

        def handler(req):
            texto, motivo = next(casos, (NAO, 'stop'))
            return resposta(texto, motivo=motivo)

        resumo, rr = self.executar_mock(handler)
        self.assertEqual(resumo['enviadas'], 40)
        self.assertIsNone(resumo['interrupcao'])
        self.assertFalse(resumo['aprovada'])
        self.assertEqual(resumo['formatos_invalidos'], 4)
        self.assertEqual(resumo['truncamentos'], 1)
        campos = ('veredito_semantico', 'formato_valido', 'bloqueio_python', 'formato_log_valido')
        self.assertEqual([tuple(r[k] for k in campos) for r in rr[:4]], [
            (None, False, False, False),
            (None, False, True, False),
            ('SIM', False, True, True),
            ('NÃO', False, False, True),
        ])

    def test_interrupcoes_preservam_resultados_e_sem_retry(self):
        def timeout(req):
            raise httpx.ReadTimeout('simulado', request=req)

        testes = (
            (lambda req: httpx.Response(429, json={}), 'http_invalido', 1),
            (timeout, 'timeout', 1),
            (lambda req: httpx.Response(200, json={}), 'envelope_invalido', 1),
            (lambda req: resposta(SIM, entrada=None), 'entrada_sem_telemetria', 2),
            (lambda req: resposta(SIM, entrada=18_000), 'reserva_entrada', 2),
        )
        for falha, motivo, avaliadas in testes:
            with self.subTest(motivo=motivo):
                chamadas = []

                def handler(req):
                    chamadas.append(req)
                    return resposta(SIM) if len(chamadas) == 1 else falha(req)

                resumo, rr = self.executar_mock(handler)
                self.assertEqual(len(chamadas), 2)
                self.assertEqual(len(rr), 2)
                self.assertTrue(rr[0]['formato_valido'])
                self.assertEqual(resumo['avaliadas'], avaliadas)
                self.assertEqual(resumo['interrupcao'], motivo)
                self.assertFalse(resumo['aprovada'])

    def test_payload_divergente_impede_primeiro_envio(self):
        def nao_enviar(req):
            self.fail('O transporte não deveria ser chamado')

        with patch.object(ensaio, 'URL', 'https://api.openai.com/v1/errado'):
            resumo, rr = self.executar_mock(nao_enviar)
        self.assertEqual(resumo['enviadas'], 0)
        self.assertEqual(resumo['interrupcao'], 'payload_divergente')
        self.assertFalse(rr[0]['enviada'])


if __name__ == '__main__':
    unittest.main()
