import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError

import processamento as pipeline
from suficiencia_operacional import classificar_suficiencia
from verificacao_llm import VerificacaoRoteada, preparar_suficiencia, verificar_informacao_suficiente


def campos(decisao, continua=None, **opcoes):
    dados = dict(decisao=decisao, dados_faltantes=[], descricao_outro=None,
                 mensagem_esclarecimento=None, objeto_recuperacao=None)
    if decisao == 'recuperar_relato':
        dados['objeto_recuperacao'] = 'horário pretendido para atendimento'
    if decisao == 'esclarecer':
        dados.update(dados_faltantes=['pais_destino'], mensagem_esclarecimento='Qual é o país de destino?')
    if continua is not None:
        dados['continua_assunto_anterior'] = continua
    dados.update(opcoes)
    return dados


class TestRoteamento(unittest.TestCase):
    def test_schema_no_transporte_chat_completions(self):
        requisicoes = []
        for pendencia, decisao, continua in (
            ((), 'responder', None), ((), 'recuperar_relato', None),
            (('Qual o prazo?',), 'esclarecer', True),
            (('Pergunta anterior',), 'recuperar_relato', False),
        ):
            with self.subTest(decisao=decisao, pendencia=pendencia):
                def responder(req):
                    wire = json.loads(req.content)
                    requisicoes.append(wire)
                    ferramenta, = wire['tools']
                    funcao = ferramenta['function']
                    propriedades = funcao['parameters']['properties']
                    self.assertTrue(funcao['strict'])
                    self.assertNotIn('informacao_suficiente', propriedades)
                    self.assertNotIn('cliente_id', propriedades)
                    self.assertEqual('continua_assunto_anterior' in propriedades, bool(pendencia))
                    self.assertEqual(set(propriedades), set(funcao['parameters']['required']))
                    args = json.dumps(campos(decisao, continua), ensure_ascii=False)
                    return httpx.Response(200, json=dict(id='mock', created=0, model='gpt-6-luna',
                        choices=[dict(index=0, finish_reason='tool_calls', message=dict(
                            role='assistant', content=None, tool_calls=[dict(
                                id='x', type='function', function=dict(name=funcao['name'], arguments=args))]))]))
                with httpx.Client(transport=httpx.MockTransport(responder)) as http:
                    llm = ChatOpenAI(model='gpt-6-luna', api_key='mock', http_client=http,
                                     http_socket_options=(), max_retries=0, use_responses_api=False,
                                     reasoning_effort='none', temperature=0)
                    saida = verificar_informacao_suficiente(
                        llm, 'Mensagem sintética', pendencia, recorte=((), False),
                        telemetria={}, roteamento_recuperacao=True)
                    self.assertEqual((saida.decisao, saida.continua_assunto_anterior), (decisao, continua))
        self.assertEqual(len(requisicoes), 4)

    def test_invariantes_e_separacao_do_prompt_B(self):
        b, classe_b = preparar_suficiencia('Pergunta', recorte=((), False))
        v, classe_v = preparar_suficiencia('Pergunta', recorte=((), False), roteamento_recuperacao=True)
        self.assertIn('informacao_suficiente=true', b)
        self.assertNotIn('objeto_recuperacao', b)
        self.assertEqual(b.split('Se suficiente,')[0], v.split('Retorne decisao=responder')[0])
        self.assertIn('informacao_suficiente', classe_b.model_fields)
        for entrada in (
            campos('recuperar_relato', objeto_recuperacao=' '),
            campos('recuperar_relato', objeto_recuperacao='x'*161),
            campos('recuperar_relato', dados_faltantes=['pais_destino']),
            campos('responder', objeto_recuperacao='horário'),
            campos('esclarecer', mensagem_esclarecimento=None),
            campos('responder', cliente_id=2),
        ):
            with self.subTest(entrada=entrada), self.assertRaises(ValidationError):
                classe_v.model_validate(entrada)
        with self.assertRaises(ValueError):
            pipeline.processar_pergunta('Pergunta', {}, roteamento_recuperacao=True)

    def turno(self, pergunta, decisao, *, pendencia=(), continua=None, falas=(), consultas=0,
              retorno=None, candidato='Você disse que pretendia ligar às 10h.',
              documentos='Política de atendimento.', veredito='NÃO', dono=1,
              falha_seletor=None, esclarecimento=None):
        estado = dict(cliente=SimpleNamespace(id=1), conversa=SimpleNamespace(id=9, cliente_id=dono),
                      session=Mock(), messages=[SystemMessage(content='Sistema')],
                      retriever=Mock(), vectorstore_saida=Mock(), vectorstore_saudacoes=Mock(),
                      llm_chat=Mock(), llm_chat_com_tools=Mock(), llm_verificador=Mock(),
                      llm_grounding=Mock(), esclarecimento_pendente=pendencia, tentativas_sem_contexto=0)
        contexto = {
            'classificar_suficiencia': Mock(return_value=VerificacaoRoteada.model_validate(
                dict(campos(decisao, **(esclarecimento or {})), continua_assunto_anterior=continua))),
            'ler_recorte': Mock(return_value=((falas, False), tuple(range(10, 10+len(falas))))),
            'buscar_contexto': Mock(return_value=documentos),
            'projetar_historico_autorizado': Mock(return_value=retorno or ('original', 'sem registro', ())),
        }
        if isinstance(retorno, Exception):
            contexto['projetar_historico_autorizado'].side_effect = retorno
        estado['session'].flush.side_effect = lambda: setattr(
            estado['session'].add_all.call_args.args[0][0], 'id', 99)
        estado['llm_chat_com_tools'].invoke.return_value = AIMessage(content='', tool_calls=[
            dict(name='buscar_historico_anterior', args={'cliente_id': 2}, id=f't{i}')
            for i in range(consultas)])
        estado['llm_chat_com_tools'].invoke.side_effect = falha_seletor
        estado['llm_chat'].stream.return_value = [AIMessageChunk(content=candidato)]
        estado['llm_grounding'].invoke.return_value = AIMessage(
            content=f'Raciocínio: simulação.\nVeredito: {veredito}', response_metadata={'finish_reason': 'stop'})
        with (patch.multiple(pipeline, **contexto),
              patch.object(pipeline, 'resumir_se_necessario'),
              patch.object(pipeline, 'contexto_admissivel', return_value=True),
              patch.object(pipeline, 'eh_intencao_saida', return_value=False),
              patch.object(pipeline, 'eh_saudacao', return_value=False)):
            resultado = pipeline.processar_pergunta(
                pergunta, estado, memoria_contextual_b=True, roteamento_recuperacao=True)
        return resultado, estado, contexto

    def test_replay_retomada_com_correcao_e_chamada_duplicada(self):
        r, e, m = self.turno('Qual horário eu disse?', 'recuperar_relato',
            pendencia=('Sobre meu atendimento anterior',), continua=True, consultas=2,
            retorno=('original', 'Corrigindo: 10h.', ((5, 'cliente', 'Corrigindo: 10h.'),)))
        self.assertFalse(r['transferiu'])
        self.assertNotIn('esclarecimento_pendente', e)
        m['classificar_suficiencia'].assert_called_once()
        m['buscar_contexto'].assert_called_once_with(e['retriever'], 'Sobre meu atendimento anterior\nQual horário eu disse?')
        m['projetar_historico_autorizado'].assert_called_once_with(1, insercao_corrente=99, falas_projetadas={})
        self.assertEqual(len(r['tool_calls']), 1)
        enviada, = [x for x in e['llm_chat'].stream.call_args.args[0] if isinstance(x, ToolMessage)]
        self.assertEqual((enviada.tool_call_id, enviada.content), ('t0', 'Corrigindo: 10h.'))
        self.assertIn('"autor":"cliente"', e['llm_grounding'].invoke.call_args.args[0])
        self.assertEqual(e['session'].commit.call_count, 2)

    def test_replays_terminais_sem_exposicao(self):
        for opcoes, motivo in (
            ({'consultas': 0}, 'historico_nao_selecionado'),
            ({'falha_seletor': httpx.ReadError('falha sintética')}, 'seletor_falhou'),
            ({'consultas': 1}, 'historico_sem_relato'),
            ({'consultas': 1, 'retorno': OperationalError(None, None, Exception())}, 'historico_falhou'),
            ({'consultas': 1, 'retorno': ('x', 'y', ((5, 'max', 'Afirmou sem prova.'),))}, 'historico_sem_relato'),
            ({'consultas': 1, 'retorno': ('x', 'y', ((5, 'cliente', 'Pode ser sábado ou domingo.'),)),
              'candidato': '###TRANSFER_HUMANO###'}, 'transfer_humano'),
            ({'consultas': 1, 'retorno': ('x', 'y', ((5, 'cliente', 'Relato de outro assunto.'),)),
              'veredito': 'SIM'}, 'grounding_falhou'),
        ):
            with self.subTest(motivo=motivo):
                r, e, m = self.turno('Recupere o horário', 'recuperar_relato',
                    pendencia=('Sobre meu atendimento',), continua=True, **opcoes)
                self.assertTrue(r['transferiu'])
                self.assertEqual(r['motivo'], motivo)
                self.assertEqual(e['esclarecimento_pendente'], ('Sobre meu atendimento',))
                self.assertEqual(e['session'].commit.call_count, 1)
                self.assertLessEqual(m['projetar_historico_autorizado'].call_count, 1)
                if motivo not in ('transfer_humano', 'grounding_falhou'):
                    e['llm_chat'].stream.assert_not_called()
                    e['llm_grounding'].invoke.assert_not_called()
                if motivo == 'historico_falhou':
                    self.assertFalse(any(isinstance(x, (AIMessage, ToolMessage)) for x in e['messages']))

    def test_controles_de_fronteira_do_roteamento(self):
        casos = [
            ('Internacional.', 'esclarecer', ('Qual o prazo do meu pedido?',), True, ()),
            ('Qual o prazo internacional do pedido e o horário que eu disse?', 'esclarecer', (), None, ()),
            ('Recupere aquilo.', 'esclarecer', (), None, ()),
            ('Quando eu pretendia ligar?', 'responder', (), None, ('Pretendo ligar às 10h.',)),
            ('Mudando de assunto: qual o horário de sábado?', 'responder', ('Prazo internacional?',), False, ()),
        ]
        for pergunta, decisao, pendencia, continua, falas in casos:
            with self.subTest(pergunta=pergunta):
                esclarecimento = (dict(dados_faltantes=['outro'], descricao_outro='assunto a buscar',
                                       mensagem_esclarecimento='O que você quer que eu procure?')
                                   if pergunta == 'Recupere aquilo.' else None)
                r, e, m = self.turno(pergunta, decisao, pendencia=pendencia, continua=continua,
                                     falas=falas, esclarecimento=esclarecimento)
                m['projetar_historico_autorizado'].assert_not_called()
                if decisao == 'esclarecer':
                    m['buscar_contexto'].assert_not_called()
                    e['llm_chat_com_tools'].invoke.assert_not_called()
                    self.assertEqual(e['esclarecimento_pendente'], (*pendencia, pergunta))
                else:
                    m['buscar_contexto'].assert_called_once_with(e['retriever'], pergunta)
                    self.assertFalse(r['transferiu'])
        r, e, m = self.turno('O que eu disse?', 'recuperar_relato', documentos='')
        self.assertEqual(r['tipo'], 'sem_contexto')
        e['llm_chat_com_tools'].invoke.assert_not_called()
        r, _, m = self.turno('O que eu disse?', 'recuperar_relato', dono=2)
        self.assertEqual(r['motivo'], 'identidade_sessao_invalida')
        m['classificar_suficiencia'].assert_not_called()
        m['projetar_historico_autorizado'].assert_not_called()

    def test_retry_herdado_repete_exatamente_o_contrato_roteado(self):
        llm = Mock()
        invocar = llm.with_structured_output.return_value.invoke
        _, schema = preparar_suficiencia('Retome o horário', recorte=((), False),
                                        roteamento_recuperacao=True)
        raw = AIMessage(content='', response_metadata={'finish_reason': 'tool_calls'})
        invocar.side_effect = [
            dict(raw=raw, parsed=None, parsing_error=None),
            dict(raw=raw, parsed=schema.model_validate(campos('recuperar_relato')), parsing_error=None),
        ]
        r = classificar_suficiencia(llm, 'Retome o horário', (), recorte=((), False),
                                    roteamento_recuperacao=True)
        self.assertEqual(r.decisao, 'recuperar_relato')
        self.assertEqual(invocar.call_count, 2)
        self.assertEqual(invocar.call_args_list[0], invocar.call_args_list[1])
        self.assertEqual(llm.with_structured_output.call_args_list[0],
                         llm.with_structured_output.call_args_list[1])
