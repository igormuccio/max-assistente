import io
import json
from contextlib import nullcontext, redirect_stdout
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from langchain_openai import ChatOpenAI

import processamento
from configuracao_modelos import configurar_modelos
from suficiencia_operacional import classificar_suficiencia

PENDENCIA = ('Qual o prazo do pedido?',)
PERGUNTA = 'Portugal. token=privado'
ARGUMENTOS = dict(informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                  mensagem_esclarecimento=None, continua_assunto_anterior=True)


def resposta(req, *, argumentos=ARGUMENTOS, motivo='tool_calls', recusa=None, headers=None):
    ferramenta = json.loads(req.content)['tools'][0]['function']['name']
    mensagem = dict(role='assistant', content=None, refusal=recusa)
    if argumentos is not None:
        mensagem['tool_calls'] = [{
            'id': 'mock-tool', 'type': 'function', 'function': {
                'name': ferramenta, 'arguments': json.dumps(argumentos) if not isinstance(argumentos, str)
                else argumentos,
            },
        }]
    return httpx.Response(200, headers=headers, json={
        'id': 'mock', 'model': 'gpt-6-luna', 'choices': [
            {'index': 0, 'finish_reason': motivo, 'message': mensagem},
        ], 'usage': {'prompt_tokens': 321, 'completion_tokens': 0},
    })


def erro(status, codigo=None, headers=None):
    return httpx.Response(status, headers=headers, json={
        'error': {'message': 'token=privado', 'code': codigo},
    })


def timeout(req):
    raise httpx.ReadTimeout('token=privado', request=req)


class TestSuficienciaOperacional(unittest.TestCase):
    def executar(self, respostas, *, fluxo=None):
        enviados = []
        roteiros = iter(respostas)

        def transporte(req):
            enviados.append(json.loads(req.content))
            item = next(roteiros)
            return item(req) if callable(item) else item

        opcoes = configurar_modelos({'MAX_MODELO_SUFICIENCIA': 'gpt-6-luna'})['suficiencia']
        with httpx.Client(transport=httpx.MockTransport(transporte), follow_redirects=False) as http:
            llm = ChatOpenAI(**opcoes, api_key='mock', base_url='https://mock.local/v1',
                             http_client=http, http_socket_options=())
            self.assertEqual(llm.root_client.max_retries, 0)
            self.assertEqual(llm.root_client.timeout, 10)
            with self.assertLogs('max.verificadores', level='INFO') as logs:
                resultado = (fluxo(llm) if fluxo else classificar_suficiencia(llm, PERGUNTA, PENDENCIA))
        self.assertNotIn('privado', '\n'.join(logs.output))
        return resultado, enviados, logs.output

    def test_falhas_recuperaveis_geram_um_segundo_payload_identico(self):
        primeiras = (
            erro(503), timeout, erro(429), lambda r: resposta(r, argumentos=None),
            lambda r: resposta(r, argumentos='{'),
            lambda r: resposta(r, argumentos='[]'),
            lambda r: resposta(r, argumentos=ARGUMENTOS | {'continua_assunto_anterior': None}),
            lambda r: resposta(r, motivo='length'),
        )
        for primeira in primeiras:
            with self.subTest(primeira=primeira):
                resultado, enviados, logs = self.executar((primeira, resposta))
                self.assertTrue(resultado.informacao_suficiente)
                self.assertEqual(len(enviados), 2)
                self.assertEqual(enviados[0], enviados[1])
                self.assertIn('resultado=repetir', logs[0])
                self.assertIn('tokens_saida=0', logs[-1])

    def test_sucesso_insuficiente_nao_repete_e_falha_persistente_transfere(self):
        insuficiente = ARGUMENTOS | {'informacao_suficiente': False, 'dados_faltantes': ['pais_destino'],
                                    'mensagem_esclarecimento': 'Qual é o país?'}
        resultado, enviados, _ = self.executar((lambda r: resposta(r, argumentos=insuficiente),))
        self.assertFalse(resultado.informacao_suficiente)
        self.assertEqual(len(enviados), 1)
        resultado, enviados, logs = self.executar((timeout, erro(503)))
        self.assertIsNone(resultado)
        self.assertEqual(len(enviados), 2)
        self.assertIn('tokens_entrada=None', logs[0])
        self.assertIn('motivo=suficiencia_falhou', logs[-1])

    def test_permanentes_e_indicacoes_de_nao_repetir(self):
        cenarios = (
            (erro(401), 'http_401'), (erro(403), 'http_403'), (erro(400), 'http_400'),
            (erro(404), 'http_404'), (erro(429, 'insufficient_quota'), 'quota_esgotada'),
            (erro(503, headers={'x-should-retry': 'false'}), 'http_503_sem_retry'),
            (erro(429, headers={'Retry-After': '11'}), 'espera_fora_do_limite'),
            (erro(429, headers={'Retry-After': 'nan'}), 'espera_fora_do_limite'),
            (erro(429, headers={'Retry-After': 'invalido'}), 'espera_invalida'),
            (erro(307, headers={'Location': 'https://mock.local/outro'}), 'http_307'),
            (lambda r: resposta(r, argumentos=None, recusa='token=privado'), 'recusa_ou_filtro'),
            (lambda r: resposta(r, motivo='content_filter'), 'recusa_ou_filtro'),
            (lambda r: resposta(r, argumentos=None, headers={'x-should-retry': 'false'}),
             'saida_ausente_sem_retry'),
        )
        for primeira, codigo in cenarios:
            with self.subTest(codigo=codigo):
                resultado, enviados, logs = self.executar((primeira,))
                self.assertIsNone(resultado)
                self.assertEqual(len(enviados), 1)
                self.assertIn(codigo, logs[0])

    def test_espera_autorizada_e_uso_da_saida_rejeitada(self):
        with patch('suficiencia_operacional.sleep') as dormir:
            resultado, enviados, logs = self.executar((
                lambda r: resposta(r, argumentos='{', headers={'retry-after-ms': '250'}), resposta,
            ))
        dormir.assert_called_once_with(.25)
        self.assertTrue(resultado.informacao_suficiente)
        self.assertEqual(len(enviados), 2)
        self.assertIn('tokens_entrada=321 tokens_saida=0', logs[0])
        self.assertIn('espera_retry_s=0.25', logs[0])
        ids = [linha.split('id=')[1].split()[0] for linha in logs if 'suficiencia_tentativa' in linha]
        self.assertEqual(len(set(ids)), 1)

    def test_transferencia_terminal_preserva_estado_e_sucesso_persiste_uma_vez(self):
        for falha in (True, False):
            with self.subTest(falha=falha):
                estado = dict(esclarecimento_pendente=PENDENCIA, messages=[],
                              tentativas_sem_contexto=0, session=Mock(), retriever=Mock(),
                              vectorstore_saida=Mock(), vectorstore_saudacoes=Mock(),
                              conversa=SimpleNamespace(id=1, cliente_id=7), cliente=SimpleNamespace(id=7))

                for papel in ('llm_chat', 'llm_chat_com_tools'):
                    estado[papel] = Mock()
                    estado[papel]._get_request_payload.return_value = {'messages': []}

                def fluxo(llm):
                    estado['llm_verificador'] = llm
                    return processamento.processar_pergunta(PERGUNTA, estado)

                def segunda(req):
                    self.assertEqual(estado['esclarecimento_pendente'], PENDENCIA)
                    self.assertFalse(estado['messages'])
                    estado['session'].commit.assert_not_called()
                    buscar.assert_not_called()
                    return erro(503) if falha else resposta(req)

                with (
                    patch.object(processamento, 'eh_intencao_saida', return_value=False) as saida,
                    patch.object(processamento, 'eh_saudacao', return_value=False) as saudacao,
                    patch.object(processamento, 'buscar_contexto', return_value='') as buscar,
                ):
                    r, enviados, _ = self.executar((erro(503), segunda), fluxo=fluxo)
                    self.assertEqual(len(enviados), 2)
                    saida.assert_called_once()
                    saudacao.assert_called_once()
                    if falha:
                        self.assertEqual(r['motivo'], 'suficiencia_falhou')
                        self.assertEqual(estado['esclarecimento_pendente'], PENDENCIA)
                        self.assertFalse(estado['messages'])
                        estado['session'].commit.assert_not_called()
                        buscar.assert_not_called()
                    else:
                        self.assertEqual(r['tipo'], 'sem_contexto')
                        estado['session'].commit.assert_called_once()
                        buscar.assert_called_once_with(estado['retriever'], f'{PENDENCIA[0]}\n{PERGUNTA}')

    def test_cli_reusa_transferencia_e_isola_cliente_de_suficiencia(self):
        with patch('configuracao_logging.configurar_logging'):
            import main
        clientes = [Mock(), Mock(), Mock(), Mock()]
        with (
            patch.object(main, 'configurar_modelos', return_value=configurar_modelos({})),
            patch.object(main, 'ChatOpenAI', side_effect=clientes) as fabrica,
            patch.object(main, 'Client') as http,
            patch.object(main, 'obter_session', return_value=nullcontext(Mock())),
            patch.object(main, 'identificar_cliente', return_value=SimpleNamespace(id=7)),
            patch.object(main, 'carregar_prompt', return_value='Prompt'),
            patch.object(main, 'carregar_base_conhecimento'),
            patch.object(main, 'carregar_indice_saudacoes'),
            patch.object(main, 'carregar_indice_saida'),
            patch.object(main, 'processar_pergunta', return_value={
                'tipo': 'resposta', 'motivo': 'suficiencia_falhou', 'reply': '',
            }) as processar,
            patch('builtins.input', return_value=PERGUNTA) as ler,
            redirect_stdout(io.StringIO()) as saida,
        ):
            main.main()
        ler.assert_called_once()
        processar.assert_called_once()
        estado = processar.call_args.args[1]
        self.assertIs(estado['llm_chat'], clientes[0])
        self.assertIs(estado['llm_grounding'], clientes[1])
        self.assertIs(estado['llm_resumo'], clientes[3])
        self.assertIs(estado['llm_verificador'], clientes[2])
        self.assertEqual(fabrica.call_args_list[2].kwargs['max_retries'], 0)
        self.assertNotIn('max_retries', fabrica.call_args_list[1].kwargs)
        self.assertEqual(fabrica.call_args_list[3].kwargs['max_retries'], 0)
        self.assertEqual(fabrica.call_args_list[3].kwargs['max_completion_tokens'], 768)
        self.assertEqual(http.call_count, 2)
        for chamada in http.call_args_list:
            self.assertEqual(chamada.kwargs, {'timeout': 10, 'follow_redirects': False})
        self.assertIn('Aguarde, vou transferir para um atendente.', saida.getvalue())
