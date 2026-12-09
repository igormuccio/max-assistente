import json
import os
import tempfile
import unittest
from contextlib import ExitStack
from functools import reduce
from pathlib import Path
from unittest.mock import patch

import httpx
from sqlalchemy import URL, create_engine

import executar_bateria_integrada_max as bateria


class StreamFragmentado(httpx.SyncByteStream):
    def __init__(self, dados, falhar=False):
        self.dados = dados
        self.falhar = falhar
        self.esgotado = False

    def __iter__(self):
        for inicio in range(0, len(self.dados), 19):
            yield self.dados[inicio:inicio + 19]
        if self.falhar:
            raise httpx.ReadError('falha simulada')
        self.esgotado = True


def resposta_sse(meta, eventos, *, com_espaco=True, completo=True):
    prefixo = b'data: ' if com_espaco else b'data:'
    dados = b''.join(prefixo + json.dumps(meta | evento).encode() + b'\n\n'
                     for evento in eventos)
    return dados + (prefixo + b'[DONE]\n\n' if completo else b'')


class ProvedorSimulado:
    def __init__(self):
        self.indices = 0
        self.roteiros = {r['id']: r for _, r in bateria.plano()}

    def __call__(self, req):
        enviado = req.extensions['max_registro']
        corpo = json.loads(req.content)
        if enviado['tipo'] == 'embeddings':
            if enviado['etapa'] == 'inicializacao':
                self.indices += 1
            indice_controle = enviado['etapa'] == 'inicializacao' and self.indices > 1
            vetor = [.5, .8660254] if indice_controle else [1., 0.]
            return httpx.Response(200, json=dict(
                model='text-embedding-ada-002',
                data=[dict(index=i, embedding=vetor) for i in range(len(corpo['input']))],
                usage={'prompt_tokens': 20, 'total_tokens': 20},
            ))

        etapa = enviado['etapa']
        roteiro = self.roteiros[enviado['roteiro']]
        turno = roteiro['turnos'][enviado['turno']-1]
        msg = {'role': 'assistant', 'content': ''}
        fim = 'stop'

        def chamada(nome, campos):
            msg['tool_calls'] = [dict(id='mock-tool', type='function',
                                      function={'name': nome, 'arguments': json.dumps(campos)})]

        if etapa == 'suficiencia':
            insuficiente = turno['resultado'] == 'esclarecimento'
            campos = dict(informacao_suficiente=not insuficiente,
                          dados_faltantes=turno['dados'], descricao_outro=None,
                          mensagem_esclarecimento='Pode informar o dado necessário?' if insuficiente else None)
            funcao = corpo['tools'][0]['function']
            if 'continua_assunto_anterior' in funcao['parameters']['required']:
                campos['continua_assunto_anterior'] = not turno['fala'].startswith('Mudando de assunto')
            chamada(funcao['name'], campos)
            fim = 'tool_calls'
        elif etapa == 'decisao_tools':
            if turno['historico']:
                chamada('buscar_historico_anterior', {})
                fim = 'tool_calls'
        elif etapa == 'geracao':
            msg['content'] = turno['exemplo']
        elif etapa == 'grounding':
            msg['content'] = 'Raciocínio: Resultado simulado.\nVeredito: NÃO'
        elif etapa == 'resumo':
            msg['content'] = 'Preferência PIX, entrega padrão; destino conforme a fala mais recente.'
        else:
            raise AssertionError(etapa)
        uso = {'prompt_tokens': 300, 'completion_tokens': 30, 'total_tokens': 330}
        meta = dict(id='mock', model='gpt-6-luna', created=1)
        if not corpo.get('stream'):
            return httpx.Response(200, json=meta | dict(choices=[
                dict(index=0, finish_reason=fim, message=msg)], usage=uso))
        assert corpo.get('stream_options') == {'include_usage': True}
        if msg.get('tool_calls'):
            msg['tool_calls'][0]['index'] = 0
        eventos = [
            dict(choices=[dict(index=0, delta=msg, finish_reason=None)]),
            dict(choices=[dict(index=0, delta={}, finish_reason=fim)]),
            dict(choices=[], usage=uso),
        ]
        return httpx.Response(200, stream=StreamFragmentado(resposta_sse(meta, eventos)),
                              headers={'content-type': 'text/event-stream'})


class TestTelemetriaStreaming(unittest.TestCase):
    def test_decisao_e_geracao_nos_quatro_cenarios_do_diagnostico(self):
        for etapa in ('decisao_tools', 'geracao'):
            for variante in ('buffer', 'fragmentado', 'sem_uso', 'sem_espaco'):
                with self.subTest(etapa=etapa, variante=variante):
                    self.verificar_stream(etapa, variante)

    def verificar_stream(self, etapa, variante):
        decisao = etapa == 'decisao_tools'
        uso = {'prompt_tokens': 100, 'completion_tokens': 9, 'total_tokens': 109}
        meta = dict(id='mock', model='gpt-6-luna', created=1)
        delta = {'role': 'assistant', 'content': 'Resposta sintética'}
        if decisao:
            delta = {'role': 'assistant', 'tool_calls': [{
                'index': 0, 'id': 'call_fake', 'type': 'function',
                'function': {'name': 'buscar_historico_anterior', 'arguments': '{}'},
            }]}
        eventos = [
            dict(choices=[dict(index=0, delta=delta, finish_reason=None)]),
            dict(choices=[dict(index=0, delta={}, finish_reason='tool_calls' if decisao else 'stop')]),
        ]
        if variante != 'sem_uso':
            eventos.append(dict(choices=[], usage=uso))
        dados = resposta_sse(meta, eventos, com_espaco=variante != 'sem_espaco')
        stream = StreamFragmentado(dados)

        def prover(req):
            payload = json.loads(req.content)
            self.assertTrue(payload['stream'])
            self.assertEqual(payload['stream_options'], {'include_usage': True})
            self.assertEqual(bool(payload.get('tools')), decisao)
            kwargs = {'content': dados} if variante == 'buffer' else {'stream': stream}
            return httpx.Response(200, headers={'content-type': 'text/event-stream'}, **kwargs)

        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            destino = Path(d)
            coleta = bateria.Coleta(destino)
            coleta.contexto = {'etapa': etapa}
            modelos, _ = bateria.componentes(stack, coleta, 'mock', httpx.MockTransport(prover))
            if decisao:
                mensagem = modelos['llm_chat_com_tools'].invoke('Entrada sintética')
                self.assertEqual(mensagem.tool_calls[0]['id'], 'call_fake')
            else:
                mensagem = reduce(lambda a, b: a + b, modelos['llm_chat'].stream('Entrada sintética'))
                self.assertEqual(mensagem.content, 'Resposta sintética')
            if variante != 'buffer':
                self.assertFalse(stream.esgotado, 'SDK deve fechar ao encontrar [DONE]')
            registros = (destino/'respostas.jsonl').read_text().splitlines()
            self.assertEqual(len(registros), 1)
            registro, = map(json.loads, registros)
            trilha, = map(json.loads, (destino/'trilha.jsonl').read_text().splitlines())
            self.assertEqual(trilha['saida_modelo'], [opcao for ev in eventos for opcao in ev['choices']])
            if variante == 'sem_uso':
                self.assertIsNone(mensagem.usage_metadata)
                self.assertEqual(registro['falha_telemetria'], 'uso_ausente')
                self.assertEqual(coleta.usd, 0)
                with self.assertRaisesRegex(bateria.Parada, 'uso_ausente'):
                    coleta.enviar(httpx.Request('POST', 'https://api.openai.com/v1/chat/completions'))
                self.assertEqual(coleta.contagens['chat'], 1)
            else:
                self.assertEqual(mensagem.usage_metadata['input_tokens'], 100)
                self.assertEqual((registro['entrada'], registro['saida']), (100, 9))
                self.assertIsNone(registro['falha_telemetria'])
                self.assertAlmostEqual(coleta.usd, 0.0000145)

    def test_interrupcao_leitura_e_interpretacao_preservam_escolhas_e_travam(self):
        escolha = {'index': 0, 'delta': {'content': 'parcial'}}
        dados = resposta_sse({}, [dict(choices=[escolha])], completo=False)
        for complemento, falhar, motivo in (
            (b'', True, 'falha_leitura_resposta'),
            (b'', False, 'stream_incompleto'),
            (b'data:{\n\ndata:[DONE]\n\n', False, 'instrumentacao_resposta'),
            (b'data:{"usage":{}}\n\ndata:[DONE]\n\n', False, 'uso_invalido'),
        ):
            with self.subTest(motivo=motivo), tempfile.TemporaryDirectory() as d:
                destino = Path(d)
                coleta = bateria.Coleta(destino)
                transporte = httpx.MockTransport(lambda _: httpx.Response(
                    200, stream=StreamFragmentado(dados + complemento, falhar),
                    headers={'content-type': 'text/event-stream'}))
                with httpx.Client(transport=transporte, event_hooks={
                        'request': [coleta.enviar], 'response': [coleta.receber]}) as http:
                    url = 'https://api.openai.com/v1/chat/completions'
                    if falhar:
                        with self.assertRaises(httpx.ReadError):
                            http.post(url, json={'model': 'gpt-6-luna'})
                    else:
                        http.post(url, json={'model': 'gpt-6-luna'})
                    with self.assertRaisesRegex(bateria.Parada, motivo):
                        http.post(url, json={'model': 'gpt-6-luna'})
                registro, = map(json.loads, (destino/'respostas.jsonl').read_text().splitlines())
                trilha, = map(json.loads, (destino/'trilha.jsonl').read_text().splitlines())
                self.assertEqual(registro['falha_telemetria'], motivo)
                self.assertEqual(trilha['saida_modelo'], [escolha])
                self.assertEqual(coleta.contagens['chat'], 1)
                self.assertEqual(coleta.usd, 0)


class TestLimitesIntegrada(unittest.TestCase):
    def test_limites_reserva_e_uso_ausente_preservam_envios(self):
        for primeiro, esperado, limites, reserva in (
            ({'prompt_tokens': 1, 'completion_tokens': 0}, 'limite_transporte', 1, .25),
            ({'prompt_tokens': 3_000_000, 'completion_tokens': 0}, 'reserva_observacional', 10, .25),
            (None, 'uso_ausente', 10, .25),
        ):
            with self.subTest(esperado=esperado), tempfile.TemporaryDirectory() as d:
                destino = Path(d)
                coleta = bateria.Coleta(destino)
                transporte = httpx.MockTransport(lambda _: httpx.Response(200, json={'usage': primeiro}))
                with (patch.dict(bateria.LIMITES, chat=limites), patch.object(bateria, 'RESERVA', reserva),
                      httpx.Client(transport=transporte, event_hooks={
                          'request': [coleta.enviar], 'response': [coleta.receber],
                      }) as http):
                    url = 'https://api.openai.com/v1/chat/completions'
                    http.post(url, json={'model': 'gpt-6-luna'})
                    with self.assertRaisesRegex(bateria.Parada, esperado):
                        http.post(url, json={'model': 'gpt-6-luna'})
                self.assertEqual(len((destino/'envios.jsonl').read_text().splitlines()), 1)
                self.assertEqual(len((destino/'respostas.jsonl').read_text().splitlines()), 1)

    @unittest.skipUnless(os.getenv('MAX_INTEGRADA_SOCKET'), 'PostgreSQL descartável necessário')
    def test_bateria_nominal_completa(self):
        engine = create_engine(URL.create('postgresql+psycopg2', username='postgres', database='postgres',
            query={'host': os.environ['MAX_INTEGRADA_SOCKET'], 'port': os.getenv('MAX_INTEGRADA_PORTA', '55432')}))
        try:
            with tempfile.TemporaryDirectory() as d:
                destino = Path(d)/'coleta'
                meta = bateria.executar(destino, 'mock', engine,
                                        transporte=httpx.MockTransport(ProvedorSimulado()))
                self.assertIsNone(meta['interrupcao'], (meta, (destino/'eventos.jsonl').read_text() if meta['interrupcao'] else ''))
                self.assertEqual(meta['atendimentos_encerrados'], 18)
                self.assertEqual(meta['envios']['chat'], 180)
                self.assertEqual(meta['envios']['embeddings'], 149)
                turnos = [json.loads(l) for l in (destino/'turnos.jsonl').read_text().splitlines()]
                self.assertEqual(len(turnos), 52)
                casos = {(r['repeticao'], r['roteiro'], r['turno']): r for r in turnos}
                self.assertEqual(len(casos), 52)
                for rep, roteiro in bateria.plano():
                    for n, esperado in enumerate(roteiro['turnos'], 1):
                        observado = casos[rep, roteiro['id'], n]
                        self.assertEqual(observado['gravadas'][0], ['cliente', esperado['fala']])
                        self.assertEqual(len(observado['gravadas']),
                                         1 if observado['resultado'].get('transferiu') else 2)
                envios = [json.loads(l) for l in (destino/'envios.jsonl').read_text().splitlines()]
                respostas = [json.loads(l) for l in (destino/'respostas.jsonl').read_text().splitlines()]
                self.assertEqual(len(envios), len(respostas))
                self.assertEqual(len({(r['tipo'], r['envio']) for r in envios}), 329)
                trilha = [json.loads(l) for l in (destino/'trilha.jsonl').read_text().splitlines()]
                for rep in (1, 2):
                    cortes = [r['turno'] for r in trilha if r.get('repeticao')==rep and r.get('resumo_instalado')]
                    self.assertEqual(cortes, [6, 10])
                    segundo, = [r for r in trilha if r.get('repeticao')==rep and r.get('turno')==10
                                and r['etapa']=='resumo' and 'entrada_modelo' in r]
                    self.assertIn('Resumo anterior:\nPreferência PIX', segundo['entrada_modelo'][0]['content'])
                historias = [r['resultado'] for r in trilha if r.get('roteiro')=='retomada-sem-historico'
                             and r.get('ferramenta')]
                self.assertEqual(len(historias), 2)
                self.assertTrue(all('sábado às 10h' not in h for h in historias))
        finally:
            engine.dispose()
