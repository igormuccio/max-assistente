import json
import tempfile
import unittest
from pathlib import Path

import httpx

from executar_experimento_d import REVISAO_A, custo_standard, executar, ler_linhas, resumo_comparativo
from executar_experimento_d import verificar_comparabilidade
from rubrica_experimento_d import revisar


class TestExperimentoD(unittest.TestCase):
    def test_rubrica_reproduz_revisao_historica(self):
        casos, _ = verificar_comparabilidade()
        turnos = {(caso['id'], i): turno for caso in casos
                  for i, turno in enumerate(caso['turnos'], 1)}
        campos = ('suficiencia_correta', 'contrato_correto', 'dado_repetido',
                  'geral_bloqueada', 'continuidade_correta', 'tipo_falha', 'gravidade')
        for linha in ler_linhas(REVISAO_A):
            recalculada = {k: v for k, v in linha.items() if k not in campos}
            revisar(recalculada, turnos[linha['caso'], linha['turno']])
            self.assertEqual([linha.get(k) for k in campos], [recalculada.get(k) for k in campos])

    def test_coleta_local_completa_e_sem_retry_estrutural(self):
        casos, _ = verificar_comparabilidade()
        entradas = {(turno['pergunta'], tuple(turno['pendencia'])) for caso in casos
                    for turno in caso['turnos']}
        falha = casos[0]['turnos'][0]['pergunta']

        def simular(request):
            body = json.loads(request.content)
            entrada = json.loads(body['messages'][0]['content'].rsplit('Entrada: ', 1)[1])
            self.assertIn((entrada['mensagem_atual'], tuple(entrada['pendencia'])), entradas)
            ferramenta = body['tools'][0]['function']
            self.assertEqual(len(ferramenta['parameters']['properties']), 5)
            dados = dict(informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                         mensagem_esclarecimento=None, continua_assunto_anterior=
                         True if entrada['pendencia'] or entrada['mensagem_atual'] == falha else None)
            mensagem = {'role': 'assistant', 'tool_calls': [{
                'id': 'mock-tool', 'type': 'function',
                'function': {'name': ferramenta['name'], 'arguments': json.dumps(dados)},
            }]}
            return httpx.Response(200, json={
                'id': 'mock', 'model': 'gpt-6-luna', 'service_tier': 'default', 'created': 1,
                'choices': [{'index': 0, 'message': mensagem, 'finish_reason': 'tool_calls'}],
                'usage': {'prompt_tokens': 1000, 'completion_tokens': 50, 'total_tokens': 1050,
                          'prompt_tokens_details': {'cached_tokens': 100},
                          'completion_tokens_details': {'reasoning_tokens': 0}},
            })

        with tempfile.TemporaryDirectory() as pasta:
            arquivo = Path(pasta) / 'd.jsonl'
            self.assertTrue(executar(arquivo, 'mock', transporte=httpx.MockTransport(simular),
                                     base_url='https://mock.local/v1'))
            registros = ler_linhas(arquivo)
            self.assertEqual(sum(r['chamadas'] for r in registros), 240)
            self.assertEqual(sum(r['resultado'] == 'estrutural' for r in registros), 10)
            resumo = resumo_comparativo(arquivo)
            self.assertEqual(resumo['historico_v2']['suficiencia']['n'], 106)
            self.assertEqual(resumo['luna_v2']['invalida']['total'], 240)
            self.assertAlmostEqual(resumo['luna_v2']['custo_estimado_usd'], 240 * .000116)

    def test_erro_api_interrompe_sem_retry_ou_vazar_mensagem(self):
        def falhar(_request):
            return httpx.Response(429, json={'error': {'message': 'texto privado de teste'}})

        with tempfile.TemporaryDirectory() as pasta:
            arquivo = Path(pasta) / 'd.jsonl'
            self.assertFalse(executar(arquivo, 'mock', transporte=httpx.MockTransport(falhar),
                                      base_url='https://mock.local/v1'))
            registros = ler_linhas(arquivo)
            self.assertIn(sum(r['chamadas'] for r in registros), range(1, 5))
            self.assertTrue(all(r['turno'] == 1 and r['repeticao'] <= 4 for r in registros))
            self.assertTrue(any(r['resultado'] == 'api' and r['status'] == 429 for r in registros))
            self.assertNotIn('texto privado de teste', arquivo.read_text())

    def test_custo_nao_trata_cache_ausente_como_zero(self):
        self.assertIsNone(custo_standard(1000, 50, None))
        self.assertAlmostEqual(custo_standard(1000, 50, 100), .000116)
