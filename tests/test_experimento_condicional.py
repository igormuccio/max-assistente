import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import httpx
from pydantic import ValidationError

from executar_experimento_condicional import ARQUIVO_D, executar, ler_linhas, resumo
from diagnostico_transporte import diagnosticar
from verificacao_llm import (
    VerificacaoInformacao, _VerificacaoComPendencia, _VerificacaoSemPendencia,
    verificar_informacao_suficiente,
)


CAMPOS = dict(informacao_suficiente=True, dados_faltantes=[],
              descricao_outro=None, mensagem_esclarecimento=None)


class TestTransporteCondicional(unittest.TestCase):
    def test_validacao_estrita_e_coerencia(self):
        for modelo, extras in ((_VerificacaoSemPendencia, {}),
                               (_VerificacaoComPendencia, {'continua_assunto_anterior': False})):
            modelo.model_validate(CAMPOS | extras)
            for invalido in (
                {'informacao_suficiente': 'true'}, {'dados_faltantes': ['desconhecido']},
                {'descricao_outro': 'sem categoria'}, {'informacao_suficiente': False},
                {'informacao_suficiente': False, 'dados_faltantes': ['outro'], 'mensagem_esclarecimento': 'Qual?'},
                {'informacao_suficiente': False, 'dados_faltantes': ['regiao', 'regiao'], 'mensagem_esclarecimento': 'Qual?'},
            ):
                with self.subTest(modelo=modelo, invalido=invalido), self.assertRaises(ValidationError):
                    modelo.model_validate(CAMPOS | extras | invalido)
        for valor in (None, 'true', 1):
            with self.assertRaises(ValidationError):
                _VerificacaoComPendencia.model_validate(CAMPOS | {'continua_assunto_anterior': valor})
        with self.assertRaises(ValidationError):
            _VerificacaoComPendencia.model_validate(CAMPOS)
        with self.assertRaises(ValidationError):
            _VerificacaoSemPendencia.model_validate(CAMPOS | {'continua_assunto_anterior': None})

    def test_prompt_conserva_blocos_historicos_e_converte(self):
        prompt_antigo = ARQUIVO_D.read_text().split('prompt = f"""', 1)[1].split('"""', 1)[0]
        for pendencia, valor in (((), None), (('Anterior',), True), (('Anterior',), False)):
            llm = Mock()
            estruturado = llm.with_structured_output.return_value
            modelo = _VerificacaoComPendencia if pendencia else _VerificacaoSemPendencia
            campos = CAMPOS | ({'continua_assunto_anterior': valor} if pendencia else {})
            estruturado.invoke.return_value = modelo.model_validate(campos)
            recebido = verificar_informacao_suficiente(llm, 'Atual', pendencia)
            self.assertIs(type(recebido), VerificacaoInformacao)
            self.assertIs(recebido.continua_assunto_anterior, valor)
            llm.with_structured_output.assert_called_once_with(modelo, method='function_calling', strict=True)
            estruturado.invoke.assert_called_once()
            enviado = estruturado.invoke.call_args.args[0]
            entrada = json.dumps({'pendencia': list(pendencia), 'mensagem_atual': 'Atual'}, ensure_ascii=False)
            blocos = prompt_antigo.replace('{entrada}', entrada).split('\n\n')
            novos = enviado.split('\n\n')
            self.assertEqual(blocos[:1] + blocos[2:], novos[:1] + novos[2:])

    def test_coleta_local_completa_e_diagnostico_sem_textos(self):
        def responder(request):
            corpo = json.loads(request.content)
            ferramenta = corpo['tools'][0]['function']
            schema = ferramenta['parameters']
            entrada = json.loads(corpo['messages'][0]['content'].rsplit('Entrada: ', 1)[1])
            campos = dict(CAMPOS)
            if entrada['pendencia']:
                self.assertEqual(schema['properties']['continua_assunto_anterior'], {'type': 'boolean'})
                self.assertIn('continua_assunto_anterior', schema['required'])
                campos['continua_assunto_anterior'] = False
            else:
                self.assertNotIn('continua_assunto_anterior', schema['properties'])
                if entrada['mensagem_atual'] == 'Qual o prazo de entrega do meu pedido?':
                    campos['descricao_outro'] = 'nome: Pessoa Sintetica; token: senha-exemplo'
            tool = {'id': 'local', 'type': 'function',
                    'function': {'name': ferramenta['name'], 'arguments': json.dumps(campos)}}
            return httpx.Response(200, json={'model': 'gpt-6-luna', 'choices': [{
                'index': 0, 'finish_reason': 'tool_calls',
                'message': {'role': 'assistant', 'tool_calls': [tool]},
            }]})

        with tempfile.TemporaryDirectory() as pasta:
            path = Path(pasta) / 'mock.jsonl'
            self.assertTrue(executar(path, 'mock', transporte=httpx.MockTransport(responder)))
            linhas = ler_linhas(path)
            self.assertEqual(len(linhas), 240)
            self.assertEqual(sum(r['chamadas'] for r in linhas), 240)
            falhas = [r for r in linhas if r['resultado'] == 'estrutural']
            self.assertEqual(len(falhas), 10)
            for falha in falhas:
                self.assertEqual(falha['diagnostico']['etapa'], 'pydantic_transporte')
                self.assertEqual(falha['diagnostico']['regras'][0]['codigo'], 'descricao_sem_outro')
                self.assertEqual(falha['projecao_transporte']['campos']['descricao_outro'], 'preenchido')
            self.assertNotIn('Pessoa Sintetica', path.read_text())
            self.assertNotIn('senha-exemplo', path.read_text())
            self.assertEqual(resumo(path)['condicional_none']['invalida']['total'], 240)

    def test_origem_indeterminada_sem_evidencia(self):
        self.assertEqual(diagnosticar(ValueError('privado'), {})['etapa'], 'origem_indeterminada')

    def test_http_429_interrompe_sem_retry(self):
        with tempfile.TemporaryDirectory() as pasta:
            path = Path(pasta) / 'erro.jsonl'
            transporte = httpx.MockTransport(lambda _: httpx.Response(429, json={'error': 'privado'}))
            self.assertFalse(executar(path, 'mock', transporte=transporte))
            linhas = ler_linhas(path)
            self.assertIn(sum(r['chamadas'] for r in linhas), range(1, 5))
            self.assertTrue(all(r['turno'] == 1 and r['repeticao'] <= 4 for r in linhas))
            self.assertNotIn('privado', path.read_text())
