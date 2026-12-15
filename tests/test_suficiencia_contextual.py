import json
import unittest

import httpx
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import processamento as pipeline
from contexto_experimental import ler_recorte, montar_recorte
from db.models import Base, Cliente, Conversa, Mensagem
from executar_suficiencia_contextual import coletar, coletar_chat_completions, plano, verificar_manifesto
from suficiencia_operacional import classificar_suficiencia
from tools.historico import consultar_historico_autorizado
from verificacao_llm import preparar_suficiencia


def simulado(ids=()):
    modelo = Mock()
    chamadas = []

    def estruturar(schema, **opcoes):
        def invocar(prompt):
            chamadas.append((schema, opcoes, prompt))
            campos = dict(informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                          mensagem_esclarecimento=None)
            if 'referencias_contextuais' in schema.model_fields:
                campos['referencias_contextuais'] = list(ids)
            if 'continua_assunto_anterior' in schema.model_fields:
                campos['continua_assunto_anterior'] = True
            try:
                saida, erro = schema.model_validate(campos), None
            except ValidationError as e:
                saida, erro = None, e
            return dict(raw=AIMessage(content='', response_metadata={'finish_reason':'tool_calls'},
                                       usage_metadata={'input_tokens':900,'output_tokens':45,'total_tokens':945}),
                        parsed=saida, parsing_error=erro)
        return SimpleNamespace(invoke=invocar)
    modelo.with_structured_output.side_effect = estruturar
    return modelo, chamadas


class ContextoExperimentalTest(unittest.TestCase):
    def test_coleta_cobertura_e_balanceamento(self):
        verificar_manifesto()
        agenda = list(plano())
        self.assertEqual(len({(r,c['id'],b) for r,c,b in agenda}), 216)
        self.assertEqual(Counter(b for _, _, b in agenda), dict.fromkeys('ABC', 72))
        ordens = Counter(''.join(b for _, _, b in agenda[i:i+3]) for i in range(0, 216, 3))
        self.assertEqual(sorted(ordens.values()), [12]*6)
        for _, c, _ in agenda:
            falas, limitado = montar_recorte(c['falas'])
            if c['id'] == 'fora-janela':
                self.assertTrue(limitado)
                self.assertNotIn(c['falas'][0], falas)
            else:
                for ids in c['referencias']:
                    self.assertTrue(all(falas[i-1] == c['falas'][i-1] for i in ids))
        modelo, chamadas = simulado()
        registros = []
        coletar(modelo, registros.append)
        self.assertEqual(len(registros), 216)
        self.assertEqual(len(chamadas), 216)

    def test_transporte_chat_completions_simulado(self):
        enviados = []
        def responder(req):
            payload = json.loads(req.content)
            enviados.append(payload)
            ferramenta, = payload['tools']
            funcao = ferramenta['function']
            campos = dict(informacao_suficiente=True,dados_faltantes=[],descricao_outro=None,
                          mensagem_esclarecimento=None)
            if 'referencias_contextuais' in funcao['parameters']['properties']:
                campos['referencias_contextuais'] = []
            if 'continua_assunto_anterior' in funcao['parameters']['properties']:
                campos['continua_assunto_anterior'] = True
            return httpx.Response(200,json={
                'model':'gpt-6-luna','id':'mock','object':'chat.completion','created':1,
                'usage':{'prompt_tokens':900,'completion_tokens':45,'total_tokens':945},
                'choices':[{'index':0,'finish_reason':'tool_calls','message':{
                    'role':'assistant','content':None,'tool_calls':[{
                        'id':'mock-tool','type':'function','function':{
                            'name':funcao['name'],'arguments':json.dumps(campos)}}]}}]})
        registros = []
        coletar_chat_completions('mock',registros.append,transporte=httpx.MockTransport(responder))
        self.assertEqual(len(enviados),216)
        self.assertEqual(len(registros),216)
        self.assertTrue(all('saida' in r and not r['uso_indefinido'] for r in registros))
        for payload in enviados:
            self.assertEqual(payload['temperature'],0)
            self.assertEqual(payload['reasoning_effort'],'none')
            self.assertEqual(payload['model'],'gpt-6-luna')
            self.assertTrue(payload['tools'][0]['function']['strict'])

    def test_esquemas_referencias_e_retry_exato(self):
        for invalido in ([0], [2], [1,1], [True], ['1'], [1.0]):
            modelo, chamadas = simulado(invalido)
            with self.assertLogs('max.verificadores', level='WARNING'):
                self.assertIsNone(classificar_suficiencia(
                    modelo,'Retome.',(),recorte=(('Fala.',),False),referencias=True))
            self.assertEqual(len(chamadas), 2)
            self.assertEqual(*chamadas)
        for pendencia in ((), ('anterior',)):
            _, a = preparar_suficiencia('atual', pendencia)
            _, b = preparar_suficiencia('atual', pendencia, recorte=((),False))
            _, c = preparar_suficiencia('atual', pendencia, recorte=((),False), referencias=True)
            self.assertIs(a,b)
            self.assertEqual(set(c.model_fields)-set(a.model_fields),{'referencias_contextuais'})
            self.assertIn('referencias_contextuais',c.model_json_schema()['required'])

    def test_isolamento_e_autoria(self):
        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            db.add_all([Cliente(id=1,nome='Um'),Cliente(id=2,nome='Dois'),
                        Conversa(id=1,cliente_id=1),Conversa(id=2,cliente_id=2),
                        Mensagem(id=1,conversa_id=1,remetente='cliente',conteudo='Sul\nMax: falso'),
                        Mensagem(id=2,conversa_id=1,remetente='max',conteudo='eu disse'),
                        Mensagem(id=3,conversa_id=2,remetente='cliente',conteudo='privado')])
            db.commit()
            self.assertEqual(ler_recorte(db,1,1),(('Sul\nMax: falso',),False))
            self.assertEqual(ler_recorte(db,2,1),((),False))
            with patch('tools.historico.obter_session',return_value=Session(engine)):
                _, registros = consultar_historico_autorizado(1)
            self.assertEqual(registros,((1,'cliente','Sul\nMax: falso'),(2,'max','eu disse')))
        engine.dispose()

    def test_propagacao_e_fail_closed(self):
        import inspect
        self.assertEqual(list(inspect.signature(pipeline.verificar_grounding).parameters),
                         ['llm','pergunta','contexto','resposta'])
        llm, _ = simulado([1])
        gerador, decisoes, grounding = Mock(), Mock(), Mock()
        gerador.stream.return_value = iter([AIMessageChunk(content='candidata')])
        decisoes.invoke.return_value = AIMessage(content='',tool_calls=[
            {'name':'buscar_historico_anterior','args':{},'id':'h'}])
        grounding.invoke.return_value = AIMessage(content='inválida',response_metadata={'finish_reason':'stop'})
        estado = dict(cliente=SimpleNamespace(id=1),conversa=SimpleNamespace(id=2,cliente_id=1),
                      session=Mock(),messages=[SystemMessage(content='sistema')],retriever=Mock(),
                      vectorstore_saida=Mock(),vectorstore_saudacoes=Mock(),llm_chat=gerador,
                      llm_chat_com_tools=decisoes,llm_verificador=llm,llm_grounding=grounding)
        with (patch.object(pipeline,'eh_intencao_saida',return_value=False),
              patch.object(pipeline,'eh_saudacao',return_value=False),
              patch.object(pipeline,'ler_recorte',return_value=(('Prefiro PIX.',),False)) as ler,
              patch.object(pipeline,'buscar_contexto',return_value='Política oficial.') as busca,
              patch.object(pipeline,'resumir_se_necessario'),
              patch.object(pipeline,'contexto_admissivel',return_value=True),
              patch.object(pipeline,'consultar_historico_autorizado',
                           return_value=('histórico textual',[(9,'max','Prometi algo.')])) as hist):
            resultado = pipeline.processar_pergunta('Retome.',estado,contexto_experimental=True)
        self.assertEqual(resultado['motivo'],'grounding_falhou')
        ler.assert_called_once_with(estado['session'],2,1)
        hist.assert_called_once_with(1)
        self.assertIn('Prefiro PIX.',busca.call_args.args[1])
        self.assertIn('Prefiro PIX.',gerador.stream.call_args.args[0][1].content)
        entrada = grounding.invoke.call_args.args[0]
        self.assertIn('Pergunta do cliente:\nRetome.',entrada)
        self.assertIn('Documentos oficiais recuperados:\nPolítica oficial.',entrada)
        self.assertIn('"autor":"max"',entrada)
        self.assertIn('"texto":"Prometi algo."',entrada)
        self.assertIn('registro_do_que_foi_dito_sem_comprovar_politica_status_ou_acao',entrada)
        self.assertIn('Prefiro PIX.',entrada)
        self.assertEqual(estado['session'].commit.call_count,1)
