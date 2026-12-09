import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from langchain_openai import ChatOpenAI
from sqlalchemy import URL, create_engine, select
from sqlalchemy.orm import Session

import processamento as pipeline
from db.models import Cliente, Conversa, Mensagem
from verificacao_llm import FalhaSaidaSuficiencia, TransferenciaSolicitada, verificar_informacao_suficiente

FIXTURE = Path(__file__).parent / 'fixtures' / 'transferencia_prioritaria_b.json'
OPCOES = dict(recorte=((), False), transferencia_prioritaria=True)


def modelo_mock(saida, *, termino='tool_calls', chamadas=1):
    def responder(request):
        schema = json.loads(request.content)['tools'][0]['function']
        calls = [dict(id=f'mock-{i}',type='function',
                      function=dict(name=schema['name'],arguments=json.dumps(saida))) for i in range(chamadas)]
        return httpx.Response(200,json=dict(id='mock',model='gpt-6-luna',created=1,object='chat.completion',
            choices=[dict(index=0,finish_reason=termino,message=dict(role='assistant',content=None,tool_calls=calls))],
            usage=dict(prompt_tokens=100,completion_tokens=12,total_tokens=112)))
    http = httpx.Client(transport=httpx.MockTransport(responder))
    modelo = ChatOpenAI(model='gpt-6-luna',temperature=0,max_retries=0,api_key='mock',
                        http_client=http,use_responses_api=False,reasoning_effort='none')
    return modelo, http


def campos(sinal, **extras):
    return dict(solicita_atendimento_humano=sinal,informacao_suficiente=None if sinal else True,
                dados_faltantes=[],descricao_outro=None,mensagem_esclarecimento=None) | extras


class TestContratoTransferencia(unittest.TestCase):
    def verificar(self, saida, pendencia=(), **opcoes):
        modelo,http=modelo_mock(saida,**opcoes)
        with http:
            return verificar_informacao_suficiente(modelo,'Fala sintética',pendencia,**OPCOES)

    def test_terminal_descarta_coerencia_binaria_e_continuidade(self):
        for pendencia,extra in [((),{}),(('Pergunta anterior.',),{'continua_assunto_anterior':True})]:
            with self.subTest(pendencia=pendencia):
                self.assertIsInstance(self.verificar(campos(True,informacao_suficiente=False,
                    dados_faltantes=['regiao','regiao'],descricao_outro='Acessório',**extra),
                    pendencia),TransferenciaSolicitada)

    def test_false_reutiliza_validacao(self):
        self.assertTrue(self.verificar(campos(False)).informacao_suficiente)
        falhas=[(campos(False,informacao_suficiente=None),()),
                (campos(False,continua_assunto_anterior=None),('Pendência anterior',)),
                (campos(False,dados_faltantes=['regiao']),())]
        for saida,pendencia in falhas:
            with self.subTest(saida=saida),self.assertRaises(FalhaSaidaSuficiencia):
                self.verificar(saida,pendencia)

    def test_transporte_invalido_nao_reconhece(self):
        testes=[(campos('true'),{}),(campos(True,extra='x'),{}),
                (campos(True,continua_assunto_anterior=False),{}),
                ({k:v for k,v in campos(True).items() if k!='solicita_atendimento_humano'},{}),
                (campos(True),{'termino':'length'}),(campos(True),{'termino':'content_filter'}),
                (campos(True),{'chamadas':2})]
        for saida,opcoes in testes:
            with self.subTest(saida=saida,opcoes=opcoes),self.assertRaises(FalhaSaidaSuficiencia):
                self.verificar(saida,**opcoes)


def indice(texto,score):
    busca=Mock()
    busca.similarity_search_with_relevance_scores.return_value=[(SimpleNamespace(page_content=texto),score)]
    return busca


def estado_basico(**extras):
    return dict(cliente=SimpleNamespace(id=1),conversa=SimpleNamespace(id=1,cliente_id=1),
                vectorstore_saida=indice('tchau',.1),vectorstore_saudacoes=indice('oi',.1),
                llm_verificador=Mock(),messages=[],session=Mock(),tentativas_sem_contexto=0,
                retriever=Mock()) | extras


def turno(pergunta,estado):
    return pipeline.processar_pergunta(pergunta,estado,memoria_contextual_b=True,transferencia_prioritaria=True)


class TestFluxoTransferencia(unittest.TestCase):
    def test_catalogo_integral_normaliza_apenas_caixa_e_bordas(self):
        for texto,score,esperado in [(' OI ',.85,'saudacao'),(' TCHAU ',.9,'saida')]:
            estado=estado_basico(vectorstore_saida=indice('tchau',.9 if esperado=='saida' else .1),
                                 vectorstore_saudacoes=indice('oi',score))
            with patch.object(pipeline,'classificar_suficiencia') as classificar:
                self.assertEqual(turno(texto,estado),dict(tipo=esperado))
                classificar.assert_not_called()
                estado['session'].add_all.assert_not_called()

    def test_score_abaixo_sem_atalho(self):
        estado=estado_basico(vectorstore_saudacoes=indice('oi',.84999))
        with patch.object(pipeline,'ler_recorte',return_value=(((),False),())), \
             patch.object(pipeline,'classificar_suficiencia',return_value=None) as classificar:
            self.assertEqual(turno('oi',estado)['motivo'],'suficiencia_falhou')
            classificar.assert_called_once()

    def test_compostos_pontuacao_e_espaco_interno_nao_viram_integrais(self):
        for texto,indice_texto in [('Oi!','oi'),('oi, me transfere','oi'),('bom  dia','bom dia'),
                                  ('oi\nme passa pra alguém','oi')]:
            estado=estado_basico(vectorstore_saudacoes=indice(indice_texto,.99))
            with patch.object(pipeline,'ler_recorte',return_value=(((),False),())), \
                 patch.object(pipeline,'classificar_suficiencia',return_value=SimpleNamespace()) as classificar, \
                 patch.object(pipeline,'buscar_contexto') as busca:
                self.assertEqual(turno(texto,estado),dict(tipo='saudacao'))
                classificar.assert_called_once()
                busca.assert_not_called()

    def test_32_entradas_tres_repeticoes_mock_terminal(self):
        entradas=json.loads(FIXTURE.read_text())
        self.assertEqual(len(entradas),32)
        self.assertEqual(sum(c['humano'] for c in entradas),16)
        for repeticao in range(3):
            for c in entradas:
                with self.subTest(id=c['id'],repeticao=repeticao):
                    saida=.9 if c.get('hit')=='saida' else .1
                    saudacao=.9 if c.get('hit')=='saudacao' else .1
                    estado=estado_basico(vectorstore_saida=indice('tchau',saida),
                        vectorstore_saudacoes=indice('oi',saudacao),esclarecimento_pendente=tuple(c['pendencia']))
                    retorno=TransferenciaSolicitada() if c['humano'] else SimpleNamespace(
                        informacao_suficiente=True, continua_assunto_anterior=False)
                    with patch.object(pipeline,'ler_recorte',return_value=(((),False),())), \
                         patch.object(pipeline,'classificar_suficiencia',return_value=retorno) as classificar, \
                         patch.object(pipeline,'buscar_contexto',return_value='') as busca, \
                         patch.object(pipeline,'projetar_historico_autorizado') as historico, \
                         patch.object(pipeline,'resumir_se_necessario') as resumo, \
                         patch.object(pipeline,'verificar_grounding') as grounding:
                        r=turno(c['fala'],estado)
                        if c['humano']:
                            self.assertEqual(r,dict(tipo='resposta',reply='',transferiu=True,motivo='transfer_humano',tool_calls=[]))
                            self.assertNotIn('esclarecimento_pendente',estado)
                            msg,=estado['session'].add_all.call_args.args[0]
                            self.assertEqual((msg.remetente,msg.conteudo),('cliente',c['fala']))
                            estado['session'].commit.assert_called_once()
                        elif c.get('integral'):
                            self.assertEqual(r,dict(tipo=c['hit']))
                            classificar.assert_not_called()
                        elif c.get('hit'):
                            self.assertEqual(r,dict(tipo=c['hit']))
                            classificar.assert_called_once()
                        else:
                            self.assertEqual(r,dict(tipo='sem_contexto',transferiu=False))
                            busca.assert_called_once()
                        if c['humano'] or c.get('hit'):
                            busca.assert_not_called()
                        historico.assert_not_called()
                        resumo.assert_not_called()
                        grounding.assert_not_called()

    @unittest.skipUnless(os.getenv('MAX_CONTEXTUAL_B_PG_SOCKET'),'PostgreSQL descartável necessário')
    def test_terminal_persiste_uma_fala_em_postgresql(self):
        engine=create_engine(URL.create('postgresql+psycopg2',username='postgres',database='postgres',
                              query={'host':os.environ['MAX_CONTEXTUAL_B_PG_SOCKET']}))
        try:
            with engine.connect() as conn, conn.begin() as tx:
                with Session(conn,join_transaction_mode='create_savepoint') as db:
                    cliente=Cliente(nome='Cliente sintético')
                    db.add(cliente);db.flush()
                    conversa=Conversa(cliente_id=cliente.id)
                    db.add(conversa);db.flush()
                    fala='Tchau, antes me passa pra um atendente'
                    modelo,http=modelo_mock(campos(True,continua_assunto_anterior=None))
                    estado=estado_basico(cliente=cliente,conversa=conversa,session=db,llm_verificador=modelo,
                        vectorstore_saida=indice('tchau',.99),esclarecimento_pendente=('Pendência anterior',))
                    with http, patch.object(pipeline,'buscar_contexto') as busca:
                        self.assertEqual(turno(fala,estado)['motivo'],'transfer_humano')
                        busca.assert_not_called()
                    registros=db.scalars(select(Mensagem).where(Mensagem.conversa_id==conversa.id)).all()
                    self.assertEqual([(m.remetente,m.conteudo) for m in registros],[('cliente',fala)])
                    self.assertNotIn('esclarecimento_pendente',estado)
                tx.rollback()
        finally:
            engine.dispose()
