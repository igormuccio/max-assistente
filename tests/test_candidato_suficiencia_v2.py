"""Equivalência local do candidato operacional com o snapshot congelado."""
import ast
import hashlib
import importlib.util
import json
import unittest
from pathlib import Path

import httpx
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

import verificacao_llm as ativo
from configuracao_modelos import configurar_modelos
from suficiencia_operacional import classificar_suficiencia

RAIZ = Path(__file__).resolve().parents[1]
SNAPSHOT = RAIZ / 'tests/fixtures/historico_condicional_v2/verificacao_llm.py'


class TestCandidatoSuficienciaV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifesto = json.loads((RAIZ / 'tests/fixtures/manifesto_alternativa_a.json').read_text())
        conteudo = SNAPSHOT.read_bytes().replace(b'\r\n', b'\n')
        assert hashlib.sha256(conteudo).hexdigest() == manifesto[SNAPSHOT.relative_to(RAIZ).as_posix()]
        spec = importlib.util.spec_from_file_location('referencia_v2', SNAPSHOT)
        cls.v2 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.v2)

    def test_renderizacao_e_ferramentas_iguais_no_fio(self):
        pergunta = 'É para Portugal, o prazo mudou?'
        for pendencia, continua in (((), None), (('Qual o prazo?', 'Internacional.'), True),
                                    (('Assunto anterior?',), False)):
            with self.subTest(pendencia=pendencia, continua=continua):
                payloads = []
                campos = dict(informacao_suficiente=False, dados_faltantes=['tempo_desde_pedido'],
                              descricao_outro=None, mensagem_esclarecimento='Quando foi postado?')
                if pendencia:
                    campos['continua_assunto_anterior'] = continua

                def transporte(req):
                    self.assertEqual(req.url.path, '/v1/chat/completions')
                    payload = json.loads(req.content)
                    payloads.append(payload)
                    funcao = payload['tools'][0]['function']
                    self.assertTrue(funcao['strict'])
                    self.assertEqual(len(funcao['parameters']['required']), 5 if pendencia else 4)
                    return httpx.Response(200, json={'model': 'gpt-6-luna', 'choices': [{
                        'index': 0, 'finish_reason': 'tool_calls', 'message': {
                            'role': 'assistant', 'tool_calls': [{
                                'id': 'mock', 'type': 'function',
                                'function': {'name': funcao['name'], 'arguments': json.dumps(campos)},
                            }],
                        },
                    }]})

                configuracao = configurar_modelos({'MAX_MODELO_SUFICIENCIA': 'gpt-6-luna'})
                self.assertEqual(configuracao['grounding']['model'], 'gpt-6-luna')
                opcoes = configuracao['suficiencia']
                self.assertIs(opcoes['use_responses_api'], False)
                with httpx.Client(transport=httpx.MockTransport(transporte), follow_redirects=False) as http:
                    llm = ChatOpenAI(**opcoes, api_key='mock', base_url='https://mock.local/v1',
                                     http_client=http, http_socket_options=())
                    ref = self.v2.verificar_informacao_suficiente(llm, pergunta, pendencia)
                    atual = classificar_suficiencia(llm, pergunta, pendencia)
                self.assertEqual(len(payloads), 2)
                self.assertEqual(payloads[0], payloads[1])
                self.assertEqual(payloads[1]['model'], 'gpt-6-luna')
                self.assertEqual(payloads[1]['reasoning_effort'], 'none')
                self.assertEqual(payloads[1]['temperature'], 0)
                self.assertEqual(atual.model_dump(mode='json'), ref.model_dump(mode='json'))
                self.assertIs(atual.continua_assunto_anterior, continua)

    def test_validadores_e_schemas_equivalentes(self):
        nomes = ('DadoFaltante', '_VerificacaoSemPendencia', '_VerificacaoComPendencia',
                 'VerificacaoInformacao')

        def definicoes(p):
            return {n.name: ast.dump(n) for n in ast.parse(p.read_text(encoding='utf-8')).body
                    if isinstance(n, ast.ClassDef) and n.name in nomes}

        self.assertEqual(set(definicoes(SNAPSHOT)), set(nomes))
        self.assertEqual(definicoes(SNAPSHOT), definicoes(RAIZ / 'src/verificacao_llm.py'))
        for nome in nomes[1:]:
            historico, atual = (getattr(modulo, nome) for modulo in (self.v2, ativo))
            self.assertEqual(atual.model_json_schema(), historico.model_json_schema())
            self.assertEqual(convert_to_openai_tool(atual, strict=True),
                             convert_to_openai_tool(historico, strict=True))
            campos = dict(informacao_suficiente=False, dados_faltantes=['tempo_desde_pedido'],
                          descricao_outro=None, mensagem_esclarecimento='  Quando foi postado?  ')
            if nome != '_VerificacaoSemPendencia':
                campos['continua_assunto_anterior'] = False
            for tipo in (historico, atual):
                self.assertEqual(tipo.model_validate(campos).mensagem_esclarecimento, 'Quando foi postado?')
                for invalido in (dict(dados_faltantes=['confirmacao_postagem']),
                                 dict(dados_faltantes=['tempo_desde_pedido'] * 2),
                                 dict(dados_faltantes=['outro']), dict(informacao_suficiente='false'),
                                 dict(informacao_suficiente=True), dict(descricao_outro='extra'),
                                 dict(mensagem_esclarecimento=' '), dict(extra=True)):
                    with self.subTest(tipo=tipo, invalido=invalido), self.assertRaises(ValidationError):
                        tipo.model_validate(campos | invalido)
                if nome == '_VerificacaoComPendencia':
                    for invalido in (None, 'true', 1):
                        with self.assertRaises(ValidationError):
                            tipo.model_validate(campos | {'continua_assunto_anterior': invalido})
                    with self.assertRaises(ValidationError):
                        tipo.model_validate({k: v for k, v in campos.items() if k != 'continua_assunto_anterior'})
                if nome == '_VerificacaoSemPendencia':
                    with self.assertRaises(ValidationError):
                        tipo.model_validate(campos | {'continua_assunto_anterior': False})
