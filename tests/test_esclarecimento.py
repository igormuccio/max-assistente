import json
import os
import sys
from uuid import uuid4
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from langchain_openai import ChatOpenAI
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from db.models import Cliente, Conversa, Mensagem
from db.session import engine
from processamento import processar_pergunta
from verificacao_llm import DadoFaltante, VerificacaoInformacao, verificar_grounding, verificar_informacao_suficiente


def resultado(*dados, mensagem=None, continua=None, descricao=None):
    return VerificacaoInformacao(
        informacao_suficiente=not dados,
        dados_faltantes=list(dados),
        descricao_outro=descricao,
        mensagem_esclarecimento=mensagem,
        continua_assunto_anterior=continua,
    )


class TestVerificador(unittest.TestCase):
    def test_seguro_generico_usa_mesmo_classificador_das_demais_perguntas(self):
        llm = Mock()
        estruturado = llm.with_structured_output.return_value
        classificacao = resultado(DadoFaltante.REGIAO, mensagem='Qual é a região?')
        estruturado.invoke.return_value = classificacao
        verificacao = verificar_informacao_suficiente(llm, 'A XYZ oferece seguro contra roubo?')
        self.assertEqual(verificacao, classificacao)
        estruturado.invoke.assert_called_once()

    def test_seguro_em_pergunta_composta_continua_no_verificador(self):
        llm = Mock()
        estruturado = llm.with_structured_output.return_value
        estruturado.invoke.return_value = resultado(
            DadoFaltante.TIPO_DESTINO, mensagem='O pedido era nacional ou internacional?'
        )
        verificacao = verificar_informacao_suficiente(
            llm, 'A XYZ oferece seguro contra roubo? Meu pedido foi extraviado.'
        )
        self.assertFalse(verificacao.informacao_suficiente)
        estruturado.invoke.assert_called_once()

    def test_schema_e_parseamento_langchain_em_transporte_local(self):
        transport = Mock()

        def responder(request):
            self.assertEqual(request.url.host, 'mock.local')
            payload = json.loads(request.content)
            tool = payload['tools'][0]['function']
            self.assertTrue(tool['strict'])
            self.assertEqual(set(tool['parameters']['required']), set(VerificacaoInformacao.model_fields))
            entrada = payload['messages'][0]['content']
            self.assertIn('Qual o prazo do meu pedido internacional?', entrada)
            self.assertIn('É para Portugal.', entrada)
            argumentos = resultado(
                DadoFaltante.TEMPO_DESDE_PEDIDO, mensagem='Quando houve confirmação de postagem?',
                continua=True,
            ).model_dump_json()
            return httpx.Response(200, json={
                'id': 'mock-completion', 'object': 'chat.completion', 'created': 1,
                'model': 'gpt-4o-mini', 'choices': [{
                    'index': 0, 'finish_reason': 'tool_calls', 'message': {
                        'role': 'assistant', 'content': None, 'tool_calls': [{
                            'id': 'mock-call', 'type': 'function',
                            'function': {'name': tool['name'], 'arguments': argumentos},
                        }],
                    },
                }],
            })

        transport.side_effect = responder
        with httpx.Client(transport=httpx.MockTransport(transport)) as client:
            llm = ChatOpenAI(model='gpt-4o-mini', api_key='local-test', base_url='https://mock.local/v1',
                             http_client=client, max_retries=0)
            verificacao = verificar_informacao_suficiente(
                llm, 'É para Portugal.', ('Qual o prazo do meu pedido internacional?',)
            )
        self.assertEqual(verificacao.dados_faltantes, [DadoFaltante.TEMPO_DESDE_PEDIDO])
        self.assertIs(verificacao.continua_assunto_anterior, True)
        transport.assert_called_once()

    def test_inconsistencias_rejeitadas(self):
        campos = resultado().model_dump()
        for alteracao in [
            {'dados_faltantes': ['regiao']},
            {'informacao_suficiente': False},
            {'mensagem_esclarecimento': 'Qual é a região?'},
            {'descricao_outro': 'descrição sem categoria'},
            {'informacao_suficiente': False, 'dados_faltantes': ['outro'],
             'mensagem_esclarecimento': 'Qual o dado?'},
            {'informacao_suficiente': False, 'dados_faltantes': ['regiao'],
             'mensagem_esclarecimento': '  '},
            {'informacao_suficiente': False, 'dados_faltantes': ['regiao', 'regiao'],
             'mensagem_esclarecimento': 'Qual é a região?'},
        ]:
            with self.subTest(alteracao=alteracao), self.assertRaises(ValidationError):
                VerificacaoInformacao.model_validate(campos | alteracao)

    def test_outro_valido_registrado_sem_expor_dados_do_cliente(self):
        llm = Mock()
        llm.with_structured_output.return_value.invoke.return_value = resultado(
            DadoFaltante.OUTRO, mensagem='Informe a unidade de prazo.', descricao='Unidade do prazo'
        )
        with self.assertLogs('max.verificadores', level='WARNING') as logs:
            verificar_informacao_suficiente(llm, 'Meu nome é Cliente Exemplo.')
        self.assertIn('OUTRO', logs.output[0])
        self.assertIn("descricao_outro='Unidade do prazo'", logs.output[0])
        self.assertNotIn('Cliente Exemplo', logs.output[0])

    def test_sanitizacao_preserva_categoria_nova_e_mascara_padroes(self):
        from verificacao_llm import _descricao_outro_para_log

        categoria = 'Licenciamento fitossanitário para remessas criogênicas'
        valores = (
            'nome: Ana-Sintetica', 'contato@example.invalid', '123.456.789-00',
            '12.345.678/0001-00', '+55 (11) 91234-5678', '12345-000',
            '4111 1111 1111 1111', '2026-11-24', 'pedido: AB-1234',
            'token=exemploPrivado', 'Bearer ABCDEF0123', 'sk-exemplo0123456789',
        )
        for valor in valores:
            with self.subTest(valor=valor):
                self.assertEqual(
                    _descricao_outro_para_log(f'{categoria}; {valor}'),
                    f'{categoria}; [omitido]',
                )

    def test_grounding_registra_decisao_e_formato_sem_texto_do_modelo(self):
        llm = Mock()
        explicacao = 'Raciocínio: A regra corresponde à pergunta.'
        for texto, termino, motivo in (
            (f'{explicacao}\nVeredito: NÃO', 'stop', 'fundamentacao_aprovada'),
            (f'  {explicacao}\r\nVeredito: NÃO  ', 'stop', 'fundamentacao_aprovada'),
            (f'{explicacao}\nVeredito: SIM', 'stop', 'fundamentacao_reprovada'),
            ('Cliente Exemplo: SIM', 'stop', 'saida_nao_confiavel'),
            ('', 'stop', 'saida_nao_confiavel'),
            (None, 'stop', 'saida_nao_confiavel'),
            ([], 'stop', 'saida_nao_confiavel'),
            ('Veredito: NÃO', 'stop', 'saida_nao_confiavel'),
            ('Raciocínio:  \nVeredito: NÃO', 'stop', 'saida_nao_confiavel'),
            (f'{explicacao}\nVeredito: SIM ou NÃO', 'stop', 'saida_nao_confiavel'),
            (f'{explicacao}\nVeredito: SIM\nVeredito: NÃO', 'stop', 'saida_nao_confiavel'),
            (f'{explicacao}\nVeredito: NÃO', 'length', 'saida_nao_confiavel'),
            (f'{explicacao}\nVeredito: NÃO', 'content_filter', 'saida_nao_confiavel'),
            (f'{explicacao}\nVeredito: NÃO', None, 'saida_nao_confiavel'),
        ):
            with self.subTest(texto=texto, termino=termino):
                llm.reset_mock()
                llm.invoke.return_value = SimpleNamespace(
                    content=texto, response_metadata={'finish_reason': termino} if termino else {},
                )
                nivel = 'WARNING' if motivo == 'saida_nao_confiavel' else 'INFO'
                with self.assertLogs('max.verificadores', level=nivel) as logs:
                    bloqueou = verificar_grounding(llm, 'pergunta', 'contexto', 'resposta')
                self.assertIs(bloqueou, motivo != 'fundamentacao_aprovada')
                llm.invoke.assert_called_once()
                self.assertEqual(len(logs.output), 1)
                self.assertIn(f'motivo={motivo}', logs.output[0])
                self.assertNotIn('Cliente Exemplo', logs.output[0])

    def test_continuidade_exige_pendencia_e_vice_versa(self):
        llm = Mock()
        invoke = llm.with_structured_output.return_value.invoke
        for pendencia, continuidade in [(('Prazo?',), None)]:
            invoke.return_value = resultado(continua=continuidade)
            with self.subTest(pendencia=pendencia), self.assertRaisesRegex(ValueError, 'continuidade'):
                verificar_informacao_suficiente(llm, 'Portugal', pendencia)


class TestEsclarecimento(unittest.TestCase):
    def setUp(self):
        for nome, retorno in [
            ('eh_intencao_saida', False), ('eh_saudacao', False),
            ('buscar_contexto', 'Política recuperada'), ('verificar_grounding', False),
        ]:
            patcher = patch(f'processamento.{nome}', return_value=retorno)
            setattr(self, nome, patcher.start())
            self.addCleanup(patcher.stop)
        self.estado = {
            'vectorstore_saida': Mock(), 'vectorstore_saudacoes': Mock(), 'retriever': Mock(),
            'session': Mock(), 'conversa': SimpleNamespace(id=42, cliente_id=7), 'cliente': SimpleNamespace(id=7),
            'messages': [SystemMessage(content='Prompt')], 'tentativas_sem_contexto': 0,
            'llm_verificador': Mock(), 'llm_chat_com_tools': Mock(), 'llm_chat': Mock(),
        }
        for papel in ('llm_chat', 'llm_chat_com_tools', 'llm_verificador'):
            self.estado[papel]._get_request_payload.side_effect = (
                lambda entrada, **_: {'messages': [
                    {'content': m.content} for m in entrada
                ] if isinstance(entrada, list) else [{'content': entrada}]}
            )
        self.estado['llm_chat_com_tools'].invoke.return_value = SimpleNamespace(tool_calls=[])
        self.estado['llm_chat'].stream.return_value = [SimpleNamespace(content='Resposta final')]
        self.classificar = Mock()
        self.estado['llm_verificador'].with_structured_output.return_value.invoke.side_effect = (
            lambda prompt: {'raw': AIMessage(content=''), 'parsed': self.classificar(prompt),
                            'parsing_error': None}
        )

    def mensagens_gravadas(self):
        return [
            (msg.remetente, msg.conteudo)
            for chamada in self.estado['session'].add_all.call_args_list
            for msg in chamada.args[0]
        ]

    def test_complementos_reverificados_e_consolidados_em_todas_as_etapas(self):
        self.classificar.side_effect = [
            resultado(DadoFaltante.TIPO_DESTINO, mensagem='O pedido é nacional ou internacional?'),
            resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual é o país?', continua=True),
            resultado(continua=True),
        ]
        original = 'Qual o prazo do meu pedido?'
        primeiro = processar_pergunta(original, self.estado)
        segundo = processar_pergunta('Internacional', self.estado)
        self.assertEqual(primeiro['tipo'], 'needs_more_information')
        self.assertEqual(segundo['mensagem_esclarecimento'], 'Qual é o país?')
        self.buscar_contexto.assert_not_called()
        self.assertEqual(self.estado['esclarecimento_pendente'], (original, 'Internacional'))
        resposta = processar_pergunta('Portugal', self.estado)
        consolidada = f'{original}\nInternacional\nPortugal'

        self.assertEqual(resposta['reply'], 'Resposta final')
        self.assertNotIn('esclarecimento_pendente', self.estado)
        self.assertEqual(self.classificar.call_count, 3)
        self.buscar_contexto.assert_called_once_with(self.estado['retriever'], consolidada)
        self.assertIn(consolidada, self.estado['llm_chat'].stream.call_args.args[0][-2].content)
        self.verificar_grounding.assert_called_once_with(
            self.estado['llm_verificador'], consolidada, 'Política recuperada', 'Resposta final'
        )
        self.assertEqual(self.mensagens_gravadas(), [
            ('cliente', original), ('max', primeiro['mensagem_esclarecimento']),
            ('cliente', 'Internacional'), ('max', 'Qual é o país?'),
            ('cliente', 'Portugal'), ('max', 'Resposta final'),
        ])
        self.assertEqual([msg.content for msg in self.estado['messages'][1:5]], [
            original, primeiro['mensagem_esclarecimento'], 'Internacional', 'Qual é o país?'
        ])

    def test_mudanca_de_assunto_substitui_pendencia_preservando_historico(self):
        self.classificar.side_effect = [
            resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual é o país?'),
            resultado(DadoFaltante.TIPO_DESTINO, mensagem='Nacional ou internacional?', continua=False),
            resultado(continua=True),
        ]
        anterior = 'Qual o prazo do meu pedido internacional?'
        nova = 'Outro assunto: um pedido diferente foi extraviado.'
        processar_pergunta(anterior, self.estado)
        processar_pergunta(nova, self.estado)
        self.assertEqual(self.estado['esclarecimento_pendente'], (nova,))
        processar_pergunta('É nacional.', self.estado)
        self.buscar_contexto.assert_called_once_with(self.estado['retriever'], f'{nova}\nÉ nacional.')
        self.assertIn(('cliente', anterior), self.mensagens_gravadas())
        self.assertIn(('max', 'Qual é o país?'), self.mensagens_gravadas())

    def test_classificador_pode_encerrar_pendencia_com_consulta_suficiente(self):
        self.classificar.side_effect = [
            resultado(DadoFaltante.REGIAO, mensagem='Qual é a região?'), resultado(continua=False)
        ]
        processar_pergunta('Meu pedido nacional está atrasado.', self.estado)
        seguro = 'A XYZ oferece seguro contra roubo?'
        resposta = processar_pergunta(seguro, self.estado)
        self.assertEqual(resposta['tipo'], 'resposta')
        self.assertNotIn('esclarecimento_pendente', self.estado)
        self.assertEqual(self.classificar.call_count, 2)
        self.buscar_contexto.assert_called_once_with(self.estado['retriever'], seguro)
        self.assertIn(('max', 'Qual é a região?'), self.mensagens_gravadas())

    def test_complemento_sem_contexto_ainda_fica_no_historico(self):
        self.classificar.side_effect = [
            resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual é o país?'), resultado(continua=True)
        ]
        self.buscar_contexto.return_value = ''
        processar_pergunta('Qual o prazo do meu pedido internacional?', self.estado)
        resposta = processar_pergunta('Portugal.', self.estado)
        self.assertEqual(resposta, {'tipo': 'sem_contexto', 'transferiu': False})
        self.assertNotIn('esclarecimento_pendente', self.estado)
        self.assertEqual(self.mensagens_gravadas()[-1], ('cliente', 'Portugal.'))
        self.estado['llm_chat'].stream.assert_not_called()

    def test_saida_estruturada_invalida_preserva_pendencia_e_historico(self):
        self.classificar.return_value = resultado(
            DadoFaltante.PAIS_DESTINO, mensagem='Qual é o país?'
        )
        original = 'Qual é o prazo do meu pedido internacional?'
        processar_pergunta(original, self.estado)
        anteriores = list(self.estado['messages'])
        gravadas = self.mensagens_gravadas()
        parser = PydanticToolsParser(tools=[VerificacaoInformacao], first_tool_only=True)

        def analisar(argumentos):
            return parser.invoke(AIMessage(
                content='', additional_kwargs={'tool_calls': [{
                    'id': 'sintetico', 'type': 'function', 'function': {
                        'name': 'VerificacaoInformacao', 'arguments': argumentos,
                    },
                }]},
            ))

        for argumentos in ('{', '[]', '{}', None, resultado().model_dump_json()):
            with self.subTest(argumentos=argumentos):
                def transporte(prompt):
                    parsed, erro = None, None
                    try:
                        if argumentos is not None:
                            parsed = analisar(argumentos)
                    except (OutputParserException, ValidationError, ValueError) as excecao:
                        erro = excecao
                    return {'raw': AIMessage(content=''), 'parsed': parsed, 'parsing_error': erro}

                llm = self.estado['llm_verificador']
                llm.with_structured_output.return_value.invoke.side_effect = transporte
                with self.assertLogs('max.verificadores', level='WARNING') as logs:
                    retorno = processar_pergunta('Portugal', self.estado)
                self.assertEqual(retorno['motivo'], 'suficiencia_falhou')
                self.assertIn('tentativa=1', logs.output[0])
                self.assertIn('tentativa=2', logs.output[1])
                self.assertNotIn('Portugal', ''.join(logs.output))
                self.assertEqual(self.estado['esclarecimento_pendente'], (original,))
                self.assertEqual(self.estado['messages'], anteriores)
                self.assertEqual(self.mensagens_gravadas(), gravadas)
                self.estado['session'].commit.assert_called_once()
                self.buscar_contexto.assert_not_called()

    @unittest.skipUnless(os.getenv('MAX_TEST_POSTGRES') == '1', 'Requer PostgreSQL local')
    def test_persistencia_com_postgres_e_modelos_simulados(self):
        with engine.connect() as conexao, conexao.begin() as transacao:
            try:
                with Session(conexao, join_transaction_mode='create_savepoint') as session:
                    cliente = Cliente(nome='Cliente sintético', email=f'{uuid4()}@example.invalid')
                    session.add(cliente)
                    session.flush()
                    conversa = Conversa(cliente_id=cliente.id)
                    session.add(conversa)
                    session.commit()
                    self.estado.update(session=session, cliente=cliente, conversa=conversa)
                    self.classificar.side_effect = [
                        resultado(DadoFaltante.TIPO_DESTINO, mensagem='Qual é o tipo de destino?'),
                        resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual é o país?', continua=True),
                        resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual dos dois países?', continua=True),
                        resultado(continua=True),
                        resultado(DadoFaltante.PAIS_DESTINO, mensagem='Qual é o destino?'),
                        resultado(continua=False),
                    ]
                    original = 'Qual o prazo do meu pedido?'
                    ambigua = 'Portugal ou Estados Unidos.'
                    correcao = 'Corrigindo: é para Portugal.'
                    outra = 'Qual o prazo de outro pedido internacional?'
                    novo_assunto = 'Qual é o horário de atendimento?'

                    entradas_geracao = []

                    def gerar(messages):
                        mensagem = messages[-1].content
                        entradas_geracao.append(mensagem.split('\n\nInformações relevantes:', 1)[0])
                        return [SimpleNamespace(content='Resposta final')]

                    self.estado['llm_chat'].stream.side_effect = gerar
                    self.estado['llm_resumo'] = Mock()
                    self.estado['llm_resumo']._get_request_payload.return_value = {'messages': []}
                    self.estado['llm_resumo'].invoke.return_value = AIMessage(
                        content='Resumo simulado', response_metadata={'finish_reason': 'stop'},
                    )
                    for entrada in (original, 'Internacional', ambigua):
                        turno = processar_pergunta(entrada, self.estado)
                        self.assertEqual(turno['tipo'], 'needs_more_information')
                    self.buscar_contexto.assert_not_called()
                    for entrada in (correcao, outra, novo_assunto):
                        processar_pergunta(entrada, self.estado)

                    linhas = session.execute(
                        select(Mensagem.remetente, Mensagem.conteudo)
                        .where(Mensagem.conversa_id == conversa.id).order_by(Mensagem.id)
                    ).all()
                    esperadas = [
                        ('cliente', original), ('max', 'Qual é o tipo de destino?'),
                        ('cliente', 'Internacional'), ('max', 'Qual é o país?'),
                        ('cliente', ambigua), ('max', 'Qual dos dois países?'),
                        ('cliente', correcao), ('max', 'Resposta final'),
                        ('cliente', outra), ('max', 'Qual é o destino?'),
                        ('cliente', novo_assunto), ('max', 'Resposta final'),
                    ]
                    self.assertEqual(linhas, esperadas)
                    from tools.historico import buscar_historico_anterior

                    # A ferramenta lê em outra sessão ORM da mesma transação isolada.
                    with patch('tools.historico.obter_session',
                               side_effect=lambda: Session(conexao, join_transaction_mode='create_savepoint')):
                        historico = buscar_historico_anterior.invoke({'cliente_id': cliente.id})
                    self.assertEqual(
                        [linha.split('] ', 1)[1] for linha in historico.splitlines()],
                        [f'{papel}: {texto}' for papel, texto in esperadas],
                    )
                    self.assertNotIn('esclarecimento_pendente', self.estado)
                    consolidada = '\n'.join((original, 'Internacional', ambigua, correcao))
                    esperadas_busca = [consolidada, novo_assunto]
                    self.assertEqual([c.args[1] for c in self.buscar_contexto.call_args_list], esperadas_busca)
                    self.assertEqual([c.args[1] for c in self.verificar_grounding.call_args_list], esperadas_busca)
                    self.assertEqual(entradas_geracao, esperadas_busca)
            finally:
                transacao.rollback()

    def test_decisao_de_ferramentas_e_stream_entregam_resposta_completa(self):
        for chamar in (False, True):
            with self.subTest(chamar=chamar):
                pergunta = 'Qual é o horário de atendimento?'
                cliente_id = self.estado['cliente'].id
                chamada = {'id': 'sintetico', 'name': 'buscar_historico_anterior',
                           'args': {'cliente_id': cliente_id}}
                decisao = AIMessage(content='', tool_calls=[chamada] if chamar else [])
                self.classificar.return_value = resultado()
                self.estado['llm_chat_com_tools'].invoke.return_value = decisao
                def gerar(mensagens):
                    ferramentas = [m for m in mensagens if isinstance(m, ToolMessage)]
                    if chamar:
                        tool, = ferramentas
                        self.assertIs(mensagens[-2], decisao)
                        self.assertEqual((tool.tool_call_id, tool.content), ('sintetico', 'Histórico sintético'))
                    else:
                        self.assertEqual(ferramentas, [])
                    return [SimpleNamespace(content=texto) for texto in ('Das ', '', '8h às 18h.')]

                self.estado['llm_chat'].stream.side_effect = gerar
                ferramenta = Mock(name='historico')
                ferramenta.name = 'buscar_historico_anterior'
                ferramenta.invoke.return_value = 'Histórico sintético'
                with patch('processamento.todas_as_tools', [ferramenta]):
                    retorno = processar_pergunta(pergunta, self.estado)
                if chamar:
                    ferramenta.invoke.assert_called_once_with({'cliente_id': cliente_id})
                else:
                    ferramenta.invoke.assert_not_called()
                self.assertEqual(retorno['reply'], 'Das 8h às 18h.')
                self.verificar_grounding.assert_called_once_with(
                    self.estado['llm_verificador'], pergunta, 'Política recuperada', 'Das 8h às 18h.')
                self.assertEqual(self.mensagens_gravadas(), [('cliente', pergunta), ('max', 'Das 8h às 18h.')])
                self.estado['session'].reset_mock()
                self.verificar_grounding.reset_mock()

    def test_schema_publico_do_historico_nao_expoe_cliente_id(self):
        from tools import todas_as_tools

        def responder(request):
            ferramenta, = json.loads(request.content)['tools']
            self.assertEqual(ferramenta['function']['name'], 'buscar_historico_anterior')
            parametros = ferramenta['function']['parameters']
            self.assertFalse(parametros.get('properties'))
            self.assertFalse(parametros.get('required'))
            self.assertNotIn('cliente_id', json.dumps(parametros))
            return httpx.Response(200, json={'model': 'gpt-6-luna', 'choices': [{
                'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'OK'},
            }]})

        with httpx.Client(transport=httpx.MockTransport(responder)) as http:
            llm = ChatOpenAI(model='gpt-6-luna', api_key='mock', base_url='https://mock.local/v1',
                             http_client=http, use_responses_api=False, max_retries=0,
                             http_socket_options=())
            llm.bind_tools(todas_as_tools).invoke('Consulta sintética')

    def test_identidade_invalida_transfere_sem_consultar_historico(self):
        for cliente, conversa in (
            (None, 7), (7, None), (True, 1), (1, True), ('7', 7), (0, 0), (-1, -1), (7, 8),
        ):
            with self.subTest(cliente=cliente, conversa=conversa):
                estado = dict(self.estado, cliente=SimpleNamespace(id=cliente),
                              conversa=SimpleNamespace(cliente_id=conversa))
                if cliente is None:
                    estado.pop('cliente')
                if conversa is None:
                    estado.pop('conversa')
                with patch('tools.historico.obter_session') as obter:
                    retorno = processar_pergunta('Retomada sintética', estado)
                    obter.assert_not_called()
                self.assertEqual(retorno['motivo'], 'identidade_sessao_invalida')
                self.assertTrue(retorno['transferiu'])
                self.classificar.assert_not_called()
                self.buscar_contexto.assert_not_called()
                self.estado['llm_chat_com_tools'].invoke.assert_not_called()
                self.estado['session'].add_all.assert_not_called()

    @unittest.skipUnless(os.getenv('MAX_TEST_POSTGRES') == '1', 'Requer PostgreSQL local')
    def test_historico_isolado_por_sessao_com_postgres(self):
        with engine.connect() as conexao, conexao.begin() as transacao:
            try:
                with Session(conexao, join_transaction_mode='create_savepoint') as session:
                    sessoes = []
                    for texto in ('Histórico sintético A.', 'Histórico sintético B.'):
                        cliente = Cliente(nome='Sintético', email=f'{uuid4()}@example.invalid')
                        session.add(cliente)
                        session.flush()
                        conversa = Conversa(cliente_id=cliente.id)
                        session.add(conversa)
                        session.flush()
                        session.add(Mensagem(conversa_id=conversa.id, remetente='cliente', conteudo=texto))
                        sessoes.append((cliente, conversa, texto))
                    session.commit()
                    self.classificar.return_value = resultado()
                    for indice, extras in ((0, {}), (1, {'inesperado': True}), (0, {'cliente_id': sessoes[1][0].id})):
                        cliente, conversa, autorizado = sessoes[indice]
                        proibido = sessoes[1 - indice][2]
                        estado = dict(self.estado, cliente=cliente, conversa=conversa, session=session,
                                      messages=[SystemMessage(content='Prompt')])
                        estado['llm_chat_com_tools'].invoke.return_value = AIMessage(content='', tool_calls=[{
                            'name': 'buscar_historico_anterior', 'id': 'consulta-sintetica', 'args': extras,
                        }])

                        def gerar(mensagens):
                            mensagem, = (m for m in mensagens if isinstance(m, ToolMessage))
                            self.assertEqual(mensagem.tool_call_id, 'consulta-sintetica')
                            self.assertIn(autorizado, mensagem.content)
                            self.assertNotIn(proibido, mensagem.content)
                            return [SimpleNamespace(content='Resposta sintética')]

                        estado['llm_chat'].stream.side_effect = gerar
                        with patch('tools.historico.obter_session', side_effect=lambda: Session(
                            conexao, join_transaction_mode='create_savepoint',
                        )) as obter:
                            retorno = processar_pergunta('Retomada sintética', estado)
                        obter.assert_called_once()
                        self.assertFalse(retorno['transferiu'])
                        self.assertEqual(retorno['reply'], 'Resposta sintética')
            finally:
                transacao.rollback()

    def test_marcador_dividido_transfere_antes_do_grounding(self):
        self.classificar.return_value = resultado()
        self.estado['llm_chat'].stream.return_value = [
            SimpleNamespace(content=texto) for texto in ('###TRANS', 'FER_HU', 'MANO###')
        ]
        pergunta = 'Quero falar com um atendente.'
        retorno = processar_pergunta(pergunta, self.estado)
        self.assertTrue(retorno['transferiu'])
        self.assertEqual(retorno['motivo'], 'transfer_humano')
        self.verificar_grounding.assert_not_called()
        self.assertEqual(self.mensagens_gravadas(), [('cliente', pergunta)])

    def test_grounding_invalido_transfere_sem_persistir_resposta(self):
        self.classificar.return_value = resultado()
        self.verificar_grounding.side_effect = verificar_grounding
        grounding = Mock()
        grounding.invoke.return_value = SimpleNamespace(
            content='Veredito: NÃO', response_metadata={'finish_reason': 'stop'},
        )
        self.estado['llm_grounding'] = grounding
        pergunta = 'Qual é o horário?'
        retorno = processar_pergunta(pergunta, self.estado)
        self.assertTrue(retorno['transferiu'])
        self.assertEqual(retorno['motivo'], 'grounding_falhou')
        self.assertEqual(self.mensagens_gravadas(), [('cliente', pergunta)])
        grounding.invoke.assert_called_once()

    def test_orcamento_apos_ferramenta_transfere_sem_geracao(self):
        self.classificar.return_value = resultado()
        self.estado['llm_chat_com_tools'].invoke.return_value = AIMessage(content='', tool_calls=[{
            'name': 'buscar_historico_anterior', 'id': 'grande', 'args': {},
        }])
        ferramenta = Mock()
        ferramenta.name = 'buscar_historico_anterior'
        ferramenta.invoke.return_value = ' histórico' * 13_000
        with patch('processamento.todas_as_tools', [ferramenta]):
            retorno = processar_pergunta('Retomada sintética', self.estado)
        self.assertEqual(retorno['motivo'], 'contexto_indisponivel')
        self.estado['llm_chat'].stream.assert_not_called()
        self.verificar_grounding.assert_not_called()
        self.assertEqual(self.mensagens_gravadas(), [('cliente', 'Retomada sintética')])

    def test_falha_do_resumo_continua_quando_cabe_e_transfere_quando_excede(self):
        self.classificar.return_value = resultado()
        mensagens = self.estado['messages']
        mensagens.extend(AIMessage(content='Fala antiga') for _ in range(10))
        self.estado['llm_resumo'] = Mock()
        self.estado['llm_resumo']._get_request_payload.return_value = {'messages': []}
        self.estado['llm_resumo'].invoke.return_value = AIMessage(content='')
        retorno = processar_pergunta('Consulta sintética', self.estado)
        self.assertFalse(retorno['transferiu'])
        self.assertIs(self.estado['messages'], mensagens)
        mensagens.append(AIMessage(content=' histórico' * 13_000))
        self.estado['llm_chat_com_tools'].invoke.reset_mock()
        retorno = processar_pergunta('Outra consulta', self.estado)
        self.assertEqual(retorno['motivo'], 'contexto_indisponivel')
        self.estado['llm_chat_com_tools'].invoke.assert_not_called()
        self.assertIs(self.estado['messages'], mensagens)
        self.assertEqual(self.estado['falhas_resumo_consecutivas'], 2)
        self.assertEqual(self.mensagens_gravadas(), [
            ('cliente', 'Consulta sintética'), ('max', 'Resposta final'), ('cliente', 'Outra consulta'),
        ])

    def test_falha_do_retrieval_registra_etapa_sem_dados_da_excecao(self):
        self.classificar.return_value = resultado()
        self.buscar_contexto.side_effect = RuntimeError('conteúdo privado da exceção')
        with self.assertLogs('max.pipeline', level='ERROR') as logs:
            with self.assertRaises(RuntimeError):
                processar_pergunta('mensagem privada do cliente', self.estado)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('etapa=retrieval tipo=RuntimeError', logs.output[0])
        self.assertNotIn('privad', logs.output[0])

    def test_pergunta_comum_sem_contexto_mantem_comportamento_anterior(self):
        self.classificar.return_value = resultado()
        self.buscar_contexto.return_value = ''
        processar_pergunta('Qual é o horário de atendimento?', self.estado)
        self.assertEqual(self.mensagens_gravadas(), [])
        self.verificar_grounding.assert_not_called()


if __name__ == '__main__':
    unittest.main()
