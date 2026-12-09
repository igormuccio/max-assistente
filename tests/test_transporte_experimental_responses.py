import json
import unittest

import httpx
from openai import OpenAI, RateLimitError

from preparar_experimento_suficiencia import resumir
from transporte_experimental_responses import FalhaTecnicaResponses, TransporteResponses

CAMPOS = dict(informacao_suficiente=True, dados_faltantes=[],
              descricao_outro=None, mensagem_esclarecimento=None)


class TestResponsesExperimental(unittest.TestCase):
    def avaliar(self, esforco='none', pendencia=(), *, status='completed', motivo=None,
                argumentos=None, uso=True, http_status=200):
        chamadas = []
        turno = dict(pergunta='Entrada sintética', pendencia=pendencia, consulta_geral=False,
                     alternativas=[{'dados': [], 'continua': True if pendencia else None}])

        def responder(request):
            chamadas.append(request)
            self.assertEqual(request.url.path, '/v1/responses')
            payload = json.loads(request.content)
            self.assertNotIn('temperature', payload)
            self.assertEqual(payload['reasoning'], {'effort': esforco})
            self.assertEqual(payload['service_tier'], 'default')
            self.assertEqual(payload['max_output_tokens'], 1024)
            self.assertFalse(payload['parallel_tool_calls'])
            self.assertFalse(payload['store'])
            self.assertEqual(request.extensions['timeout']['read'], 45)
            ferramenta, = payload['tools']
            self.assertTrue(ferramenta['strict'])
            schema = ferramenta['parameters']
            esperados = set(CAMPOS) | ({'continua_assunto_anterior'} if pendencia else set())
            self.assertEqual(set(schema['required']), esperados)
            self.assertEqual(set(schema['properties']), esperados)
            self.assertFalse(schema['additionalProperties'])
            if pendencia:
                self.assertEqual(schema['properties']['continua_assunto_anterior'], {'type': 'boolean'})
            self.assertEqual(payload['tool_choice'], {'type': 'function', 'name': ferramenta['name']})
            if http_status != 200:
                return httpx.Response(http_status, json={'error': {'message': 'privado'}})
            args = CAMPOS | ({'continua_assunto_anterior': True} if pendencia else {})
            return httpx.Response(200, json={
                'id': 'resp_mock', 'object': 'response', 'created_at': 1, 'model': 'gpt-6-luna',
                'service_tier': 'default', 'status': status,
                'incomplete_details': {'reason': motivo} if motivo else None,
                'output': [{'type': 'reasoning', 'id': 'rs_mock', 'summary': []},
                           {'type': 'function_call', 'call_id': 'local', 'name': ferramenta['name'],
                            'arguments': json.dumps(args) if argumentos is None else argumentos}],
                'usage': {'input_tokens': 800, 'output_tokens': 100, 'total_tokens': 900,
                          'input_tokens_details': {'cached_tokens': 20},
                          'output_tokens_details': {'reasoning_tokens': 42 if esforco == 'low' else 0}}
                if uso else None,
            })

        with httpx.Client(transport=httpx.MockTransport(responder)) as http:
            cliente = OpenAI(api_key='teste', base_url='https://mock.local/v1', http_client=http)
            adaptador = TransporteResponses(cliente, esforco)
            try:
                return adaptador.avaliar(dict(caso='mock', turno=1, consulta_geral=False,
                                             categoria='mock', repeticao=1,
                                             continuidade_aplicavel=bool(pendencia)), turno)
            finally:
                self.assertEqual(len(chamadas), 1)

    def test_quatro_combinacoes_e_telemetria(self):
        for esforco in ('none', 'low'):
            for pendencia in ((), ('Anterior',)):
                with self.subTest(esforco=esforco, pendencia=pendencia):
                    r = self.avaliar(esforco, pendencia)
                    self.assertEqual(r['resultado'], 'valida')
                    self.assertTrue(r['contrato_correto'])
                    self.assertEqual((r['status'], r['status_resposta'], r['resposta_id']),
                                     (200, 'completed', 'resp_mock'))
                    self.assertEqual((r['tokens_entrada'], r['tokens_saida'], r['tokens_cache']), (800, 100, 20))
                    self.assertEqual(r['tokens_raciocinio'], 42 if esforco == 'low' else 0)

    def test_incompletas_distintas_mesmo_com_objeto_aproveitavel(self):
        linhas = [self.avaliar()]
        for motivo, codigo in (('max_output_tokens', 'truncamento_limite_saida'),
                               ('content_filter', 'resposta_incompleta')):
            r = self.avaliar('low', status='incomplete', motivo=motivo)
            self.assertEqual(r['resultado'], 'estrutural')
            self.assertEqual(r['diagnostico']['codigo'], codigo)
            self.assertNotIn('saida', r)
            self.assertEqual(r['tokens_raciocinio'], 42)
            linhas.append(r)
        medidas = resumir(linhas)
        self.assertEqual((medidas['invalida']['n'], medidas['invalida']['total']), (2, 3))
        self.assertEqual((medidas['suficiencia']['n'], medidas['suficiencia']['total']), (1, 3))

    def test_json_invalido_e_pydantic_sem_vazamento(self):
        r = self.avaliar(argumentos='{privado')
        self.assertEqual(r['diagnostico']['codigo'], 'argumentos_json_invalidos')
        r = self.avaliar(argumentos=json.dumps(CAMPOS | {'descricao_outro': 'privado'}))
        self.assertEqual(r['diagnostico']['etapa'], 'pydantic_transporte')
        self.assertNotIn('privado', json.dumps(r))

    def test_ausencia_de_uso_distinta_de_zero(self):
        r = self.avaliar(uso=False)
        self.assertIsNone(r['tokens_raciocinio'])
        self.assertIsNone(r['tokens_saida'])

    def test_status_tecnico_e_sem_retry_em_429(self):
        with self.assertRaises(FalhaTecnicaResponses):
            self.avaliar(status='failed')
        with self.assertRaises(RateLimitError):
            self.avaliar(http_status=429)
