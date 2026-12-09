import asyncio
import json
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import SystemMessage
from sqlalchemy import URL, create_engine, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

import processamento as pipeline
import transferencia_independente as transferencia
from db.models import Cliente, Conversa, Mensagem


def resposta(argumentos='{"solicita_atendimento_humano":true}', *, modelo='gpt-6-luna',
             termino='tool_calls', recusa=None, quantidade=1, usage=True):
    return httpx.Response(200, json=dict(
        id='mock', object='chat.completion', created=0, model=modelo,
        choices=[dict(index=0, finish_reason=termino, message=dict(
            role='assistant', content=None, refusal=recusa,
            tool_calls=[dict(id='mock', type='function', function=dict(
                name='classificar', arguments=argumentos)) for _ in range(quantidade)]
        ))], usage=dict(prompt_tokens=10, completion_tokens=4, total_tokens=14) if usage else None,
    ))


class TestTransporte(unittest.TestCase):
    def executar(self, *retornos, prazo=10, anterior=None):
        enviados = []
        async def responder(request):
            enviados.append(request.content)
            atual = retornos[len(enviados)-1]
            if callable(atual):
                return await atual(request)
            return atual
        with (patch.dict(os.environ, OPENAI_API_KEY='sintetica'),
              patch.object(transferencia, 'ORCAMENTO_SEGUNDOS', prazo)):
            resultado = asyncio.run(transferencia._classificar(
                transferencia._payload('Pode me encaminhar?', anterior),
                time.monotonic(), transporte=httpx.MockTransport(responder)))
        return resultado, enviados

    def test_retry_um_envio_adicional_identico(self):
        veredito, enviados = self.executar(
            httpx.Response(503, headers={'Retry-After': '0'}), resposta(),
            anterior=('max', 'Você quer falar com alguém?'))
        self.assertIs(veredito, True)
        self.assertEqual(len(enviados), 2)
        self.assertEqual(enviados[0], enviados[1])
        corpo = json.loads(enviados[0])
        self.assertEqual(corpo, transferencia._payload(
            'Pode me encaminhar?', ('max', 'Você quer falar com alguém?')))
        self.assertEqual(corpo['messages'][-1]['content'],
                         'Assistente (fala imediatamente anterior): Você quer falar com alguém?\n'
                         'Cliente (mensagem atual): Pode me encaminhar?')

    def test_negativo_legitimo_e_uso_ausente(self):
        resultado, enviados = self.executar(resposta(
            '{"solicita_atendimento_humano":false}', usage=False))
        self.assertIs(resultado, False)
        self.assertEqual(len(enviados), 1)
        self.assertEqual(json.loads(enviados[0])['messages'][-1]['content'], 'Pode me encaminhar?')

    def test_erros_nao_recuperaveis(self):
        casos = (
            resposta('{"solicita_atendimento_humano":1}'),
            resposta('{"solicita_atendimento_humano":"true"}'),
            resposta('{"solicita_atendimento_humano":true,"extra":0}'),
            resposta('{"solicita_atendimento_humano":true,"solicita_atendimento_humano":false}'),
            resposta('{"solicita_atendimento_humano":'), resposta(termino='length'),
            resposta(recusa='recusado'), resposta(quantidade=2), resposta(quantidade=0),
            resposta(modelo='outro'), httpx.Response(401), httpx.Response(307),
            httpx.Response(429, json={'error': {'code': 'insufficient_quota'}}),
            httpx.Response(503, headers={'x-should-retry': 'false'}),
            httpx.Response(503, headers={'Retry-After': '60'}),
            httpx.Response(503, headers={'retry-after-ms': 'NaN'}),
        )
        for indice, retorno in enumerate(casos):
            with self.subTest(indice=indice):
                resultado, enviados = self.executar(retorno)
                self.assertIsNone(resultado)
                self.assertEqual(len(enviados), 1)

    def test_timeout_de_io_com_saldo_admite_repeticao(self):
        async def falhar(request):
            raise httpx.ReadTimeout('simulado', request=request)
        resultado, enviados = self.executar(falhar, resposta())
        self.assertIs(resultado, True)
        self.assertEqual(len(enviados), 2)
        self.assertEqual(enviados[0], enviados[1])

    def test_falha_persistente_limita_envios(self):
        resultado, enviados = self.executar(httpx.Response(503), httpx.Response(503))
        self.assertIsNone(resultado)
        self.assertEqual(len(enviados), 2)

    def test_timeout_cancela_envio_e_impede_retry(self):
        async def travar(_):
            await asyncio.sleep(60)
        with self.assertLogs('max.verificadores', level='WARNING') as logs:
            resultado, enviados = self.executar(travar, prazo=0.15)
        self.assertIsNone(resultado)
        self.assertEqual(len(enviados), 1)
        self.assertIn('prazo_esgotado', '\n'.join(logs.output))

    def test_espera_e_segunda_tentativa_partilham_prazo(self):
        cancelado = []
        async def travar(_):
            try:
                await asyncio.sleep(60)
            finally:
                cancelado.append(time.monotonic())
        inicio = time.monotonic()
        resultado, enviados = self.executar(
            httpx.Response(503, headers={'Retry-After': '0.1'}), travar, prazo=0.4)
        self.assertIsNone(resultado)
        self.assertEqual(len(enviados), 2)
        self.assertEqual(len(cancelado), 1)
        self.assertLess(cancelado[0] - inicio, 1)


class TestPipeline(unittest.TestCase):
    def estado(self):
        return dict(cliente=SimpleNamespace(id=1), conversa=SimpleNamespace(id=3, cliente_id=1),
                    session=Mock(), messages=[SystemMessage(content='Resumo interno')],
                    esclarecimento_pendente=('Pendência sintética',),
                    vectorstore_saida=Mock(), vectorstore_saudacoes=Mock())

    def test_positivo_e_contingencia_sao_terminais_com_persistencia_unica(self):
        for decisao, origem in ((True, 'intencao_confirmada'), (None, 'contingencia_operacional')):
            for sem_saudacao in (False, True):
                with self.subTest(decisao=decisao, sem_saudacao=sem_saudacao):
                    estado = self.estado()
                    fala = 'Oi, me passa para alguém e me diz o prazo?'
                    with (patch.object(pipeline, 'ler_fala_anterior', return_value=('max', 'Olá')) as ler,
                          patch.object(pipeline, 'classificar_transferencia', return_value=decisao) as llm,
                          patch.object(pipeline, 'eh_intencao_saida') as saida,
                          patch.object(pipeline, 'eh_saudacao') as saudacao,
                          patch.object(pipeline, 'classificar_suficiencia') as suf,
                          patch.object(pipeline, 'buscar_contexto') as busca,
                          patch.object(pipeline, 'verificar_grounding') as grounding):
                        r = pipeline.processar_pergunta(
                            fala, estado, memoria_contextual_b=True, transferencia_independente=True,
                            sem_filtro_saudacao=sem_saudacao)
                    ler.assert_called_once_with(estado['session'], 3, 1)
                    llm.assert_called_once_with(fala, ('max', 'Olá'))
                    for etapa in (saida, saudacao, suf, busca, grounding):
                        etapa.assert_not_called()
                    self.assertTrue(r['transferiu'])
                    self.assertEqual(r['origem_transferencia'], origem)
                    self.assertEqual(r['reply'], '')
                    self.assertEqual(r['tool_calls'], [])
                    estado['session'].commit.assert_called_once()
                    registro, = estado['session'].add_all.call_args.args[0]
                    self.assertEqual((registro.remetente, registro.conteudo), ('cliente', fala))
                    self.assertNotIn('esclarecimento_pendente', estado)
                    self.assertEqual(len(estado['messages']), 1)

    def test_contraste_saudacao_apos_negativo_e_referencia_sem_classificador(self):
        for novo, sem, esperado in ((False, False, 'saudacao'), (True, False, 'saudacao'),
                                    (True, True, 'resposta')):
            with self.subTest(novo=novo, sem=sem):
                estado = self.estado()
                estado['llm_verificador'] = Mock()
                with (patch.object(pipeline, 'ler_fala_anterior', return_value=None),
                      patch.object(pipeline, 'classificar_transferencia', return_value=False) as llm,
                      patch.object(pipeline, 'eh_intencao_saida', return_value=False),
                      patch.object(pipeline, 'eh_saudacao', return_value=True) as saudacao,
                      patch.object(pipeline, 'ler_recorte', return_value=(((), False), ())),
                      patch.object(pipeline, 'classificar_suficiencia', return_value=None) as suf):
                    r = pipeline.processar_pergunta('Oi', estado, memoria_contextual_b=True,
                                                    transferencia_independente=novo, sem_filtro_saudacao=sem)
                self.assertEqual(r['tipo'], esperado)
                self.assertEqual(llm.call_count, int(novo))
                self.assertEqual(saudacao.call_count, int(not sem))
                self.assertEqual(suf.call_count, int(sem))

    def test_identidade_invalida_antes_da_leitura(self):
        estado = self.estado()
        estado['cliente'].id = True
        with (patch.object(pipeline, 'ler_fala_anterior') as ler,
              patch.object(pipeline, 'classificar_transferencia') as llm):
            r = pipeline.processar_pergunta('Oi', estado, memoria_contextual_b=True,
                                            transferencia_independente=True)
        self.assertEqual(r['motivo'], 'identidade_sessao_invalida')
        ler.assert_not_called()
        llm.assert_not_called()
        estado['session'].add_all.assert_not_called()

    def test_falha_na_leitura_do_antecedente_aciona_contingencia_sem_envio(self):
        estado = self.estado()
        with (patch.object(pipeline, 'ler_fala_anterior', side_effect=SQLAlchemyError),
              patch.object(pipeline, 'classificar_transferencia') as llm,
              patch.object(pipeline, 'eh_intencao_saida') as saida):
            r = pipeline.processar_pergunta('Uma frase sintética', estado, memoria_contextual_b=True,
                                            transferencia_independente=True)
        self.assertEqual(r['origem_transferencia'], 'contingencia_operacional')
        llm.assert_not_called()
        saida.assert_not_called()
        estado['session'].rollback.assert_called_once()
        estado['session'].commit.assert_called_once()

    def test_falha_de_persistencia_preserva_pendencia_e_encaminhamento(self):
        estado = self.estado()
        estado['session'].commit.side_effect = SQLAlchemyError('não registrar conteúdo')
        with (patch.object(pipeline, 'ler_fala_anterior', return_value=None),
              patch.object(pipeline, 'classificar_transferencia', return_value=True),
              self.assertLogs('max.pipeline', level='INFO') as logs):
            r = pipeline.processar_pergunta('Humano, por favor', estado, memoria_contextual_b=True,
                                            transferencia_independente=True)
        self.assertTrue(r['transferiu'])
        self.assertEqual(r['origem_transferencia'], 'intencao_confirmada')
        estado['session'].rollback.assert_called_once()
        self.assertIn('esclarecimento_pendente', estado)
        self.assertNotIn('não registrar conteúdo', '\n'.join(logs.output))

    @unittest.skipUnless(os.getenv('MAX_CONTEXTUAL_B_PG_SOCKET'), 'PostgreSQL descartável necessário')
    def test_postgresql_autoria_isolamento_compactacao_e_persistencia(self):
        db = create_engine(URL.create('postgresql+psycopg2', username='postgres', database='postgres',
                                      query={'host': os.environ['MAX_CONTEXTUAL_B_PG_SOCKET']}))
        try:
            with db.connect() as conn, conn.begin() as txn:
                with Session(conn, join_transaction_mode='create_savepoint') as sessao:
                    clientes = [Cliente(nome=f'Sintético {n}') for n in range(2)]
                    sessao.add_all(clientes)
                    sessao.flush()
                    atual, vizinha, alheia = [Conversa(cliente_id=clientes[n].id) for n in (0, 0, 1)]
                    sessao.add_all([atual, vizinha, alheia])
                    sessao.flush()
                    anterior = 'Você deseja falar com um atendente?'
                    self.assertIsNone(transferencia.ler_fala_anterior(sessao, atual.id, clientes[0].id))
                    sessao.add_all([Mensagem(conversa_id=c.id, remetente=autor, conteudo=texto)
                                    for c, autor, texto in (
                                        (atual, 'cliente', 'Preciso confirmar'),
                                        (atual, 'max', anterior),
                                        (atual, 'system', 'Interno'),
                                        (vizinha, 'cliente', 'Sessão distinta'),
                                        (alheia, 'cliente', 'Cliente distinto'))])
                    sessao.commit()
                    estado = self.estado() | dict(session=sessao, conversa=atual, cliente=clientes[0])
                    self.assertIsNone(transferencia.ler_fala_anterior(sessao, alheia.id, clientes[0].id))
                    with patch.object(pipeline, 'classificar_transferencia', return_value=True) as llm:
                        r = pipeline.processar_pergunta('Pode sim', estado, memoria_contextual_b=True,
                                                        transferencia_independente=True)
                    self.assertTrue(r['transferiu'])
                    llm.assert_called_once_with('Pode sim', ('max', anterior))
                    registros = sessao.scalars(select(Mensagem).where(Mensagem.conversa_id == atual.id)
                                              .order_by(Mensagem.id)).all()
                    self.assertEqual([x.conteudo for x in registros],
                                     ['Preciso confirmar', anterior, 'Interno', 'Pode sim'])
                    self.assertEqual(transferencia.ler_fala_anterior(sessao, atual.id, clientes[0].id),
                                     ('cliente', 'Pode sim'))
                    self.assertNotIn('esclarecimento_pendente', estado)
                txn.rollback()
        finally:
            db.dispose()
