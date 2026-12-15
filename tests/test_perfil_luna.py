import json
import unittest
from unittest.mock import patch

import httpx
from langchain_core.tools import tool

from verificar_compatibilidade_luna import PROTOCOLO, TETO_SAIDA, executar
from configuracao_modelos import configurar_modelos


class TestConfiguracaoLuna(unittest.TestCase):
    def test_padrao_utiliza_luna(self):
        opcoes = configurar_modelos({})

        for papel in ('geracao', 'suficiencia', 'grounding', 'resumo'):
            self.assertEqual(opcoes[papel]['model'], 'gpt-6-luna')
            self.assertIs(opcoes[papel]['use_responses_api'], False)
            self.assertEqual(opcoes[papel]['reasoning_effort'], 'none')
            self.assertEqual(
                opcoes[papel]['temperature'],
                .3 if papel == 'geracao' else 0
            )

        self.assertIs(opcoes['geracao']['streaming'], True)

    def test_timeout_e_zero_retries_apenas_na_suficiencia(self):
        for ambiente, segundos in (({}, 10), ({'MAX_TIMEOUT_SUFICIENCIA': '2.5'}, 2.5)):
            opcoes = configurar_modelos(ambiente)
            self.assertEqual(opcoes['suficiencia']['timeout'], segundos)
            self.assertEqual(opcoes['suficiencia']['max_retries'], 0)
            for papel in ('geracao', 'grounding', 'resumo'):
                self.assertNotIn('timeout', opcoes[papel])
                self.assertNotIn('max_retries', opcoes[papel])
        for valor in ('nan', 'inf', '0', '-1', 'inválido'):
            with self.assertRaisesRegex(ValueError, 'MAX_TIMEOUT_SUFICIENCIA'):
                configurar_modelos({'MAX_TIMEOUT_SUFICIENCIA': valor})

    def test_luna_opt_in_e_override_por_papel(self):
        opcoes = configurar_modelos({
            'MAX_MODELO_CHAT': ' gpt-6-luna ', 'MAX_MODELO_GROUNDING': 'gpt-4o-mini',
        })
        for papel in ('geracao', 'suficiencia', 'resumo'):
            self.assertEqual(opcoes[papel]['model'], 'gpt-6-luna')
            self.assertIs(opcoes[papel]['use_responses_api'], False)
            self.assertEqual(opcoes[papel]['reasoning_effort'], 'none')
        self.assertEqual(opcoes['grounding'], {'model': 'gpt-4o-mini', 'temperature': 0})


class TestEnsaioLuna(unittest.TestCase):
    def executar_mock(self, *, falhar_em=None, uso_grande=False):
        resultados, requisicoes = [], []

        def simular(request):
            self.assertEqual(request.url.host, 'mock.local')
            self.assertEqual(request.url.path, '/v1/chat/completions')
            etapa, temperatura, stream, limite, termino = PROTOCOLO[len(requisicoes)]
            body = json.loads(request.content)
            requisicoes.append(body)
            self.assertEqual(body['model'], 'gpt-6-luna')
            self.assertEqual(body['reasoning_effort'], 'none')
            self.assertEqual(body['temperature'], temperatura)
            self.assertIs(body['stream'], stream)
            self.assertEqual(body['max_completion_tokens'], limite)
            self.assertEqual(body['service_tier'], 'default')
            if etapa == falhar_em:
                return httpx.Response(429, json={'error': {'message': 'mensagem sintética omitida'}})
            uso = {
                'prompt_tokens': 1_000 if not uso_grande else 11_999,
                'completion_tokens': 10, 'total_tokens': 1_010,
                'prompt_tokens_details': {'cached_tokens': 20},
                'completion_tokens_details': {'reasoning_tokens': 0},
            }
            meta = dict(id='local', model='gpt-6-luna-teste', created=1,
                        system_fingerprint='fp_teste', service_tier='default')
            msg = {'role': 'assistant', 'content': None}
            if etapa.startswith('suficiencia_'):
                ferramenta = body['tools'][0]['function']
                self.assertTrue(ferramenta['strict'])
                com_pendencia = etapa.endswith('_com_pendencia')
                self.assertEqual(len(ferramenta['parameters']['properties']), 5 if com_pendencia else 4)
                campos = {'informacao_suficiente': True, 'dados_faltantes': [],
                          'descricao_outro': None, 'mensagem_esclarecimento': None}
                if com_pendencia:
                    campos['continua_assunto_anterior'] = True
                msg['tool_calls'] = [dict(id='tool-local', type='function', function={
                    'name': ferramenta['name'], 'arguments': json.dumps(campos),
                })]
            elif etapa == 'decisao_com_tool':
                msg['tool_calls'] = [dict(id='tool-local', type='function', function={
                    'name': body['tools'][0]['function']['name'], 'arguments': '{"cliente_id":42}',
                })]
            else:
                msg['content'] = 'Veredito: NÃO' if etapa == 'grounding' else 'Texto sintético.'
            if etapa == 'geracao_com_tool_message':
                self.assertNotIn('tools', body)
                self.assertEqual(body['messages'][-1]['tool_call_id'], 'tool-local')
                self.assertEqual(body['messages'][-1]['role'], 'tool')
            if not stream:
                return httpx.Response(200, json=meta | dict(
                    object='chat.completion', usage=uso,
                    choices=[dict(index=0, finish_reason=termino, message=msg)]))
            self.assertTrue(body['stream_options']['include_usage'])
            if msg.get('tool_calls'):
                msg['tool_calls'][0]['index'] = 0

            def evento(choices, **kwargs):
                return 'data: ' + json.dumps(meta | dict(
                    object='chat.completion.chunk', choices=choices) | kwargs) + '\n\n'

            payload = evento([dict(index=0, delta=msg, finish_reason=None)])
            payload += evento([dict(index=0, delta={}, finish_reason=termino)])
            payload += evento([], usage=uso) + 'data: [DONE]\n\n'
            return httpx.Response(200, text=payload, headers={'content-type': 'text/event-stream'})

        # O ensaio registrado usava o schema anterior, com ID público.
        @tool
        def buscar_historico_anterior(cliente_id: int) -> str:
            """Representa o schema histórico somente para o transporte simulado."""
            raise AssertionError('O ensaio não executa a ferramenta')

        with patch('verificar_compatibilidade_luna.buscar_historico_anterior', buscar_historico_anterior):
            ok = executar('chave-sintetica', resultados.append,
                          transporte=httpx.MockTransport(simular), base_url='https://mock.local/v1')
        return ok, resultados, requisicoes

    def test_oito_chamadas_stream_tool_e_telemetria(self):
        ok, resultados, requisicoes = self.executar_mock()
        self.assertTrue(ok, resultados)
        self.assertEqual(len(resultados), 8)
        self.assertEqual(len(requisicoes), 8)
        self.assertEqual(sum(x['max_completion_tokens'] for x in requisicoes), TETO_SAIDA)
        self.assertTrue(all(x['uso']['cache'] == 20 for x in resultados))
        self.assertEqual(resultados[5]['modelo_retornado'], 'gpt-6-luna-teste')
        self.assertEqual(resultados[0]['uso']['raciocinio'], 0)
        self.assertTrue(all(x['finish_reason'] for x in resultados))

    def test_erro_http_sem_retry_ou_vazamento_de_mensagem(self):
        ok, resultados, requisicoes = self.executar_mock(falhar_em='decisao_com_tool')
        self.assertFalse(ok)
        self.assertEqual(len(requisicoes), 3)
        self.assertEqual(resultados[-1]['http_status'], 429)
        self.assertNotIn('mensagem sintética omitida', str(resultados))

    def test_reserva_de_entrada_impede_segunda_requisicao(self):
        ok, resultados, requisicoes = self.executar_mock(uso_grande=True)
        self.assertFalse(ok)
        self.assertEqual(len(requisicoes), 1)
        self.assertEqual(resultados[-1]['chamadas'], 0)
        self.assertIn('Reserva local', resultados[-1]['motivo'])
