import asyncio
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import main as cli
import processamento as pipeline
from classificador_entrada import DecisaoEntrada, _ler_decisao, _payload
from transferencia_independente import _classificar
from test_transferencia_independente import resposta


class TestContrato(unittest.TestCase):
    def executar(self, retornos):
        pedidos = []
        async def responder(request):
            pedidos.append(request.content)
            return retornos[len(pedidos) - 1]

        with patch.dict(os.environ, OPENAI_API_KEY='sintetica'):
            resultado = asyncio.run(_classificar(
                _payload('Oi, pode me encaminhar?', ('max', 'Quer falar com uma pessoa?')),
                time.monotonic(), transporte=httpx.MockTransport(responder), ler_veredito=_ler_decisao))
        return resultado, pedidos

    def test_schema_e_remessa_unica_para_as_tres_acoes(self):
        for acao, mensagem in (('saudacao', 'Olá, em que posso ajudar?'),
                              ('transferir', None), ('prosseguir', None)):
            with self.subTest(acao=acao):
                saida, pedidos = self.executar([resposta(json.dumps({
                    'acao':acao,'mensagem_saudacao':mensagem}))])
                self.assertEqual(saida, DecisaoEntrada(acao,mensagem))
                self.assertEqual(len(pedidos), 1)
                corpo = json.loads(pedidos[0])
                funcao = corpo['tools'][0]['function']
                self.assertTrue(funcao['strict'])
                self.assertFalse(funcao['parameters']['additionalProperties'])
                self.assertEqual(set(funcao['parameters']['required']), {'acao','mensagem_saudacao'})
                self.assertEqual(set(funcao['parameters']['properties']['acao']['enum']),
                                 {'saudacao','transferir','prosseguir'})
                self.assertIn('Assistente (fala imediatamente anterior)', corpo['messages'][-1]['content'])

    def test_incoerencias_acionam_falha_sem_retry(self):
        for argumentos in (
            '{"acao":"saudacao","mensagem_saudacao":"  "}',
            '{"acao":"saudacao","mensagem_saudacao":null}',
            '{"acao":"transferir","mensagem_saudacao":"Olá!"}',
            '{"acao":"prosseguir","mensagem_saudacao":""}',
            '{"acao":"outro","mensagem_saudacao":null}',
            '{"acao":"prosseguir"}', '{"acao":"saudacao","mensagem_saudacao":4}',
            '{"acao":"saudacao","acao":"transferir","mensagem_saudacao":null}',
        ):
            with self.subTest(argumentos=argumentos):
                resultado,pedidos = self.executar([resposta(argumentos)])
                self.assertIsNone(resultado)
                self.assertEqual(len(pedidos),1)

    def test_retry_transitorio_identico(self):
        resultado,pedidos = self.executar([
            httpx.Response(503), resposta('{"acao":"transferir","mensagem_saudacao":null}')])
        self.assertEqual(resultado.acao, 'transferir')
        self.assertEqual(len(pedidos),2)
        self.assertEqual(pedidos[0],pedidos[1])


class TestRoteamentoEntrada(unittest.TestCase):
    def estado(self):
        return dict(cliente=SimpleNamespace(id=1), conversa=SimpleNamespace(id=2, cliente_id=1),
                    session=Mock(), messages=[], esclarecimento_pendente=('Qual o prazo?',),
                    vectorstore_saida=Mock(), llm_verificador=Mock())

    def test_saudacao_resposta_gerada_sem_afetar_estado(self):
        estado = self.estado()
        with (patch.object(pipeline,'ler_fala_anterior',return_value=None),
              patch.object(pipeline,'classificar_entrada',return_value=DecisaoEntrada(
                  'saudacao','Bom dia! Posso ajudar?')) as classificar,
              patch.object(pipeline,'eh_intencao_saida') as saida,
              patch.object(pipeline,'classificar_suficiencia') as suficiencia):
            resultado = pipeline.processar_pergunta('Oi',estado,memoria_contextual_b=True,roteamento_entrada=True)
        self.assertEqual(resultado,{'tipo':'saudacao','mensagem_saudacao':'Bom dia! Posso ajudar?'})
        self.assertEqual(estado['esclarecimento_pendente'],('Qual o prazo?',))
        self.assertEqual(estado['messages'],[])
        estado['session'].commit.assert_not_called()
        classificar.assert_called_once()
        saida.assert_not_called()
        suficiencia.assert_not_called()

    def test_transferencia_antes_de_saida_e_de_suficiencia(self):
        for decisao, origem in ((DecisaoEntrada('transferir',None),'intencao_confirmada'),
                                (None,'contingencia_operacional')):
            estado = self.estado()
            with (patch.object(pipeline,'ler_fala_anterior',return_value=None),
                  patch.object(pipeline,'classificar_entrada',return_value=decisao),
                  patch.object(pipeline,'eh_intencao_saida') as saida,
                  patch.object(pipeline,'classificar_suficiencia') as suficiencia):
                retorno = pipeline.processar_pergunta('Tchau, quero uma pessoa',estado,
                                                     memoria_contextual_b=True,roteamento_entrada=True)
            self.assertEqual(retorno['origem_transferencia'],origem)
            estado['session'].commit.assert_called_once()
            self.assertNotIn('esclarecimento_pendente',estado)
            saida.assert_not_called()
            suficiencia.assert_not_called()

    def test_cumprimento_com_pedido_chega_intacto_a_suficiencia_sem_indice(self):
        estado = self.estado()
        pergunta = 'Oi, é para Portugal'
        with (patch.object(pipeline,'ler_fala_anterior',return_value=('max','Para qual país?')),
              patch.object(pipeline,'classificar_entrada',return_value=DecisaoEntrada('prosseguir',None)),
              patch.object(pipeline,'eh_intencao_saida',return_value=False),
              patch.object(pipeline,'eh_saudacao') as filtro,
              patch.object(pipeline,'ler_recorte',return_value=(((),False),())),
              patch.object(pipeline,'classificar_suficiencia',return_value=None) as suficiencia):
            pipeline.processar_pergunta(pergunta,estado,memoria_contextual_b=True,roteamento_entrada=True)
        self.assertEqual(suficiencia.call_args.args[1:],(pergunta,('Qual o prazo?',)))
        filtro.assert_not_called()

    def test_cli_experimental_nao_carrega_indice_e_exibe_texto_gerado(self):
        with (patch.multiple(cli, carregar_prompt=Mock(return_value='Sistema'), carregar_base_conhecimento=Mock(),
                             carregar_indice_saudacoes=Mock(side_effect=AssertionError('índice desnecessário')),
                             carregar_indice_saida=Mock(), ChatOpenAI=Mock(), obter_session=MagicMock(),
                             identificar_cliente=Mock(return_value=SimpleNamespace(id=1)),
                             processar_pergunta=Mock(side_effect=[
                                 {'tipo':'saudacao','mensagem_saudacao':'Bem-vindo!'},
                                 {'tipo':'saida'}])),
              patch('builtins.input',side_effect=['Oi','Tchau']),
              patch('builtins.print') as escrever):
            cli.main(roteamento_entrada=True)
            self.assertNotIn('vectorstore_saudacoes',cli.processar_pergunta.call_args.args[1])
            escrever.assert_any_call('Max:','Bem-vindo!')
