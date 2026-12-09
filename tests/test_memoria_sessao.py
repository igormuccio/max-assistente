import json
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI

from memoria_sessao import (
    LIMITE_SAIDA_RESUMO, PREFIXO_RESUMO, TIMEOUT_RESUMO, contexto_admissivel, resumir_se_necessario,
)
from tools import todas_as_tools


def retorno(texto='Resumo válido', termino='stop', **kwargs):
    return AIMessage(content=texto, response_metadata={'finish_reason': termino}, **kwargs)


class TestMemoriaSessao(unittest.TestCase):
    def setUp(self):
        self.modelo = Mock()
        self.modelo._get_request_payload.side_effect = lambda entrada, **_: {
            'messages': [{'content': m.content} for m in entrada]
            if isinstance(entrada, list) else [{'content': entrada}]
        }

    def test_limiar_e_dois_cortes_com_resumo_anterior(self):
        sistema = SystemMessage(content='Política original')
        mensagens = [sistema, *[HumanMessage(content=f'Fala {n}') for n in range(10)]]
        estado = {'messages': mensagens}
        resumir_se_necessario(estado, self.modelo)
        self.modelo.invoke.assert_not_called()
        mensagens.append(HumanMessage(content='Fala 10'))
        self.modelo.invoke.side_effect = [retorno('Fato antigo'), retorno('Fato atualizado')]
        resumir_se_necessario(estado, self.modelo)
        self.assertIs(estado['messages'][0], sistema)
        for atual, original in zip(estado['messages'][2:], mensagens[-4:]):
            self.assertIs(atual, original)
        estado['messages'].extend(HumanMessage(content=f'Correção: {n}') for n in range(7))
        resumir_se_necessario(estado, self.modelo)
        prompt = self.modelo.invoke.call_args.args[0]
        self.assertIn('Resumo anterior:\nFato antigo', prompt)
        self.assertIn('Cliente: Correção: 0', prompt)
        self.assertNotIn('Correção: 6', prompt)
        self.assertNotIn('Política original', prompt)
        self.assertEqual(estado['messages'][1].content, PREFIXO_RESUMO + 'Fato atualizado')
        self.assertEqual(estado['falhas_resumo_consecutivas'], 0)

    def test_grupo_de_ferramentas_integro_no_corte(self):
        chamada = AIMessage(content='', tool_calls=[
            {'id': i, 'name': 'historico', 'args': {}} for i in ('a', 'b')
        ])
        grupo = [chamada, *[ToolMessage(content=i, tool_call_id=i) for i in ('a', 'b')]]
        recentes = [*grupo, *[HumanMessage(content='continuação') for _ in range(3)]]
        estado = {'messages': [SystemMessage(content='Sistema'),
                               *[HumanMessage(content='Antiga') for _ in range(7)], *recentes]}
        self.modelo.invoke.return_value = retorno()
        resumir_se_necessario(estado, self.modelo)
        self.assertEqual(estado['messages'][2:], recentes)
        mensagens = estado['messages'][:2] + recentes[:-1]
        mensagens.remove(grupo[2])
        self.assertFalse(contexto_admissivel(self.modelo, mensagens))

    def test_falhas_consecutivas_preservam_lista_e_orcamento_rejeita_candidata(self):
        mensagens = [SystemMessage(content='Sistema'), *[HumanMessage(content='Fala') for _ in range(11)]]
        estado = {'messages': mensagens}
        request = httpx.Request('POST', 'https://mock.local')
        self.modelo.invoke.side_effect = [
            retorno(' '), retorno('parcial', 'length'), retorno(termino=None),
            retorno([], 'stop'), retorno(additional_kwargs={'refusal': 'recusa'}),
            retorno(tool_calls=[{'id': 'a', 'name': 'historico', 'args': {}}]),
            httpx.ReadTimeout('timeout', request=request), retorno(), retorno(),
        ]
        for n in range(1, 9):
            resumir_se_necessario(estado, self.modelo, aceitar_contexto=lambda _: False)
            self.assertIs(estado['messages'], mensagens)
            self.assertEqual(estado['falhas_resumo_consecutivas'], n)
            self.assertEqual(self.modelo.invoke.call_count, n)
        resumir_se_necessario(estado, self.modelo)
        self.assertEqual(estado['falhas_resumo_consecutivas'], 0)
        self.assertIsNot(estado['messages'], mensagens)

    def test_estimativa_inclui_schema_e_tool_message_serializados(self):
        llm = ChatOpenAI(model='gpt-6-luna', api_key='mock', use_responses_api=False,
                         reasoning_effort='none', streaming=True, temperature=.3)
        bound = llm.bind_tools(todas_as_tools)
        historico = [SystemMessage(content='Sistema'), HumanMessage(content='Consulta')]
        payload = llm._get_request_payload(historico, **bound.kwargs)
        self.assertIn('tools', payload)
        with patch('memoria_sessao.json.dumps', wraps=json.dumps) as serializar:
            self.assertTrue(contexto_admissivel(bound, historico))
            self.assertEqual(serializar.call_args.args[0]['tools'], payload['tools'])
        historico.extend([AIMessage(content='', tool_calls=[
            {'id': 'a', 'name': 'buscar_historico_anterior', 'args': {}},
        ]), ToolMessage(content=' histórico' * 13_000, tool_call_id='a')])
        self.assertFalse(contexto_admissivel(llm, historico, stream=True))
        with patch('memoria_sessao.tiktoken.get_encoding', side_effect=OSError):
            self.assertFalse(contexto_admissivel(llm, historico))

    def test_cliente_de_resumo_envia_uma_vez_com_teto(self):
        enviados = []

        def falhar(req):
            enviados.append(json.loads(req.content))
            return httpx.Response(503, json={'error': {'message': 'Falha sintética'}})

        with httpx.Client(transport=httpx.MockTransport(falhar), follow_redirects=False) as http:
            modelo = ChatOpenAI(model='gpt-4o-mini', api_key='mock', base_url='https://mock.local/v1',
                                 http_client=http, http_socket_options=(), max_retries=0,
                                 timeout=TIMEOUT_RESUMO, max_completion_tokens=LIMITE_SAIDA_RESUMO)
            mensagens = [SystemMessage(content='Sistema'), *[HumanMessage(content='Fala') for _ in range(11)]]
            estado = {'messages': mensagens}
            resumir_se_necessario(estado, modelo)
        self.assertIs(estado['messages'], mensagens)
        self.assertEqual(len(enviados), 1)
        self.assertEqual(enviados[0]['max_completion_tokens'], 768)
