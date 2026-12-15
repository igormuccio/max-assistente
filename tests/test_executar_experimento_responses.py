import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from threading import Barrier, Lock
from time import monotonic, sleep

import httpx
from openai import OpenAI

from executar_experimento_responses import executar, ler_linhas, relatorio


def resposta(payload, *, entrada=800, truncada=False):
    tool = payload['tools'][0]
    campos = dict(informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                  mensagem_esclarecimento=None)
    if 'continua_assunto_anterior' in tool['parameters']['properties']:
        campos['continua_assunto_anterior'] = True
    if truncada:
        campos['mensagem_esclarecimento'] = 'token: segredo-sintetico'
    return httpx.Response(200, json={
        'id': 'resp_mock', 'object': 'response', 'model': 'gpt-6-luna', 'created_at': 1,
        'status': 'incomplete' if truncada else 'completed',
        'incomplete_details': {'reason': 'max_output_tokens'} if truncada else None,
        'output': [dict(type='function_call', name=tool['name'], call_id='mock',
                        arguments=json.dumps(campos))],
        'usage': dict(input_tokens=entrada, output_tokens=100, total_tokens=entrada + 100,
                      input_tokens_details={'cached_tokens': 20},
                      output_tokens_details={'reasoning_tokens': 42 if payload['reasoning']['effort'] == 'low' else 0}),
    })


class TestColetaPareada(unittest.TestCase):
    def coletar(self, path, simular):
        with httpx.Client(transport=httpx.MockTransport(simular)) as http:
            with OpenAI(api_key='mock', base_url='https://mock.local/v1', http_client=http) as cliente:
                return executar(path, cliente)

    def test_simulacao_integral(self):
        trava = Lock()
        em_voo = 0
        pico = 0
        chamadas = []
        def simular(req):
            nonlocal em_voo, pico
            payload = json.loads(req.content)
            self.assertEqual(req.url.path, '/v1/responses')
            self.assertNotIn('temperature', payload)
            pendencia = len(payload['tools'][0]['parameters']['required']) == 5
            esforco = payload['reasoning']['effort']
            with trava:
                em_voo += 1
                pico = max(pico, em_voo)
                chamadas.append((esforco, pendencia))
                numero = len(chamadas)
            sleep(.002)
            with trava:
                em_voo -= 1
            return resposta(payload, truncada=numero == 3)

        with tempfile.TemporaryDirectory() as pasta:
            path = Path(pasta) / 'integral.jsonl'
            self.assertEqual(self.coletar(path, simular),
                             {'requisicoes': 480, 'tokens_entrada_reportados': 384000,
                              'motivo_interrupcao': None, 'completo': True})
            r = ler_linhas(path)
            self.assertEqual(len(chamadas), 480)
            self.assertEqual(pico, 4)
            self.assertEqual(chamadas[:4], [('none', False), ('low', False), ('low', True), ('none', True)])
            self.assertEqual(Counter(x['braco'] for x in r), {'none': 240, 'low': 240})
            pares = defaultdict(list)
            for x in r:
                pares[x['repeticao'], x['caso'], x['turno']].append(x)
            self.assertEqual(len(pares), 240)
            por_turno = defaultdict(Counter)
            for (_, caso, turno), linhas in pares.items():
                ordem = tuple(x['braco'] for x in linhas)
                self.assertIn(ordem, (('none', 'low'), ('low', 'none')))
                self.assertEqual([x['posicao'] for x in linhas], [1, 2])
                por_turno[caso, turno][ordem] += 1
            self.assertTrue(all(sorted(vezes.values()) == [5, 5] for vezes in por_turno.values()))
            medidas = relatorio(path)['bracos']
            self.assertEqual(medidas['low']['invalida']['n'], 1)
            self.assertEqual(medidas['low']['diagnosticos'], {'truncamento_limite_saida': 1})
            self.assertEqual(medidas['low']['suficiencia']['total'], 240)
            self.assertFalse(medidas['low']['aceitacao']['invalida'])
            self.assertEqual(medidas['low']['tokens_raciocinio'], 42 * 240)
            self.assertEqual(medidas['none']['tokens_raciocinio'], 0)
            for m in medidas.values():
                self.assertEqual(m['tokens_saida'], 100 * 240)
                self.assertAlmostEqual(m['custo_estimado_usd'], 240 * .0001282)
            self.assertNotIn('segredo-sintetico', path.read_text())

    def test_parada_tecnica_drena_outros_tres_em_voo(self):
        trava = Lock()
        barreira = Barrier(4)
        chamadas = 0
        with tempfile.TemporaryDirectory() as pasta:
            path = Path(pasta) / 'falha.jsonl'
            def simular(req):
                nonlocal chamadas
                with trava:
                    chamadas += 1
                    numero = chamadas
                if numero > 4:
                    barreira.wait(timeout=5)
                    if numero == 5:
                        return httpx.Response(429, json={'error': {'message': 'segredo-sintetico'}})
                    prazo = monotonic() + 5
                    while 'falha_tecnica' not in path.read_text() and monotonic() < prazo:
                        sleep(.005)
                    self.assertIn('falha_tecnica', path.read_text())
                return resposta(json.loads(req.content))
            r = self.coletar(path, simular)
            self.assertEqual(chamadas, 8)
            self.assertEqual(r['requisicoes'], 8)
            self.assertEqual(r['motivo_interrupcao'], 'falha_tecnica')
            self.assertEqual(sum(x['resultado'] == 'api' for x in ler_linhas(path)), 1)
            self.assertNotIn('segredo-sintetico', path.read_text())
            with self.assertRaises(ValueError):
                relatorio(path)

    def test_reserva_de_entrada_bloqueia_envio_seguinte(self):
        with tempfile.TemporaryDirectory() as pasta:
            path = Path(pasta) / 'reserva.jsonl'
            r = self.coletar(path, lambda req: resposta(json.loads(req.content), entrada=110000))
            self.assertEqual(r['requisicoes'], 4)
            self.assertEqual(r['tokens_entrada_reportados'], 440000)
            self.assertEqual(r['motivo_interrupcao'], 'reserva_entrada')
