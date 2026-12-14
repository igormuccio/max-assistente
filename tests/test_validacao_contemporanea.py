"""Asserções locais com manifesto próprio, sem executar coletas históricas."""

import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import httpx
from langchain_openai import ChatOpenAI
from sqlalchemy import URL, create_engine

import executar_bateria_integrada_max as base
import executar_suficiencia_contextual as contextual
from contexto_experimental import montar_recorte
from executar_validacao_contemporanea import executar_v2, verificar_manifesto
from test_suficiencia_contextual import simulado
from verificacao_llm import verificar_informacao_suficiente


def entradas_contextuais():
    for repeticao, caso, braco in contextual.plano():
        recorte = montar_recorte(caso['falas']) if braco != 'A' else None
        yield repeticao, caso, braco, recorte


def classificar(modelo, registrar):
    for _, caso, braco, recorte in entradas_contextuais():
        uso = {}
        saida = verificar_informacao_suficiente(
            modelo, caso['pergunta'], tuple(caso['pendencia']),
            recorte=recorte, referencias=braco == 'C', telemetria=uso)
        registrar((saida, uso))


class TestValidacaoContemporanea(unittest.TestCase):
    @unittest.skipUnless(os.getenv('MAX_V2_NOMINAL_SOCKET'), 'PostgreSQL descartável necessário')
    def test_v2_nominal(self):
        engine = create_engine(URL.create('postgresql+psycopg2', username='postgres', database='v2nominal',
            query={'host': os.environ['MAX_V2_NOMINAL_SOCKET']}))
        try:
            with tempfile.TemporaryDirectory() as d:
                destino = Path(d) / 'simulacao'
                meta = executar_v2(destino, engine)

                def registros(nome):
                    return [json.loads(l) for l in (destino / f'{nome}.jsonl').read_text().splitlines()]

                turnos = registros('turnos')
                self.assertEqual(meta['atendimentos_encerrados'], 18)
                self.assertEqual(len(turnos), 52)
                self.assertEqual(meta['envios'], {'chat': 180, 'embeddings': 149})
                chaves = lambda linhas: {(l['tipo'], l['envio']) for l in linhas}
                envios, respostas = registros('envios'), registros('respostas')
                self.assertEqual(len(envios), len(respostas))
                self.assertEqual(len(chaves(envios)), 329)
                self.assertEqual(chaves(envios), chaves(respostas))
                self.assertTrue(all(r['custo_usd'] is not None and not r['falha_telemetria'] for r in respostas))
                oraculos = [(rep, roteiro['id'], i, t) for rep, roteiro in base.plano()
                            for i, t in enumerate(roteiro['turnos'], 1)]
                for (rep, nome, numero, esperado), observado in zip(oraculos, turnos, strict=True):
                    self.assertEqual((observado['repeticao'], observado['roteiro'], observado['turno']),
                                     (rep, nome, numero))
                    gravadas = observado['gravadas']
                    self.assertEqual(gravadas[0], ['cliente', esperado['fala']])
                    resultado = observado['resultado']
                    if resultado.get('transferiu'):
                        self.assertEqual(len(gravadas), 1)
                    else:
                        texto = (resultado['mensagem_esclarecimento']
                                 if resultado['tipo'] == 'needs_more_information' else resultado['reply'])
                        self.assertEqual(gravadas, [['cliente', esperado['fala']], ['max', texto]])
                trilha = registros('trilha')
                for rep in (1, 2):
                    self.assertEqual([r['turno'] for r in trilha if r.get('repeticao') == rep
                                      and r.get('resumo_instalado')], [6, 10])
                    segundo, = [r for r in trilha if r.get('repeticao') == rep and r.get('turno') == 10
                                and r['etapa'] == 'resumo' and 'entrada_modelo' in r]
                    self.assertIn('Resumo anterior:\nPreferência PIX', segundo['entrada_modelo'][0]['content'])
                historias = [r['resultado'] for r in trilha if r.get('roteiro') == 'retomada-sem-historico'
                             and r.get('ferramenta')]
                self.assertEqual(len(historias), 2)
                self.assertTrue(all('sábado às 10h' not in h for h in historias))
        finally:
            engine.dispose()

    def test_agenda_contextual(self):
        verificar_manifesto()
        agenda = list(entradas_contextuais())
        self.assertEqual(len({(r, c['id'], b) for r, c, b, _ in agenda}), 216)
        self.assertEqual(Counter(b for _, _, b, _ in agenda), dict.fromkeys('ABC', 72))
        ordens = Counter(''.join(b for _, _, b, _ in agenda[i:i+3]) for i in range(0, len(agenda), 3))
        self.assertEqual(sorted(ordens.values()), [12] * 6)
        for _, caso, braco, recorte in agenda:
            if braco == 'A':
                self.assertIsNone(recorte)
                continue
            falas, limitado = recorte
            if caso['id'] == 'fora-janela':
                self.assertTrue(limitado)
                self.assertNotIn(caso['falas'][0], falas)
            else:
                for ids in caso['referencias']:
                    self.assertTrue(all(falas[i-1] == caso['falas'][i-1] for i in ids))
        modelo, chamadas = simulado()
        registros = []
        classificar(modelo, registros.append)
        self.assertEqual(len(registros), 216)
        self.assertEqual(len(chamadas), 216)

    def test_serializacao_contextual_simulada(self):
        verificar_manifesto()
        enviados = []

        def responder(req):
            self.assertEqual(req.url.path, '/v1/chat/completions')
            payload = json.loads(req.content)
            enviados.append(payload)
            ferramenta, = payload['tools']
            funcao = ferramenta['function']
            propriedades = funcao['parameters']['properties']
            campos = dict(informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                          mensagem_esclarecimento=None)
            if 'referencias_contextuais' in propriedades:
                campos['referencias_contextuais'] = []
            if 'continua_assunto_anterior' in propriedades:
                campos['continua_assunto_anterior'] = True
            return httpx.Response(200, json={
                'model': 'gpt-6-luna', 'id': 'mock', 'object': 'chat.completion', 'created': 1,
                'usage': {'prompt_tokens': 900, 'completion_tokens': 45, 'total_tokens': 945},
                'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {
                    'role': 'assistant', 'content': None, 'tool_calls': [{
                        'id': 'mock-tool', 'type': 'function', 'function': {
                            'name': funcao['name'], 'arguments': json.dumps(campos)}}]}}]})

        registros = []
        with httpx.Client(transport=httpx.MockTransport(responder), trust_env=False) as http:
            modelo = ChatOpenAI(api_key='mock', http_client=http, http_socket_options=(), **contextual.MODELO)
            classificar(modelo, registros.append)
        self.assertEqual(len(enviados), 216)
        self.assertEqual(len(registros), 216)
        self.assertTrue(all(u['input_tokens'] == 900 and u['output_tokens'] == 45 for _, u in registros))
        for (_, caso, braco, _), payload in zip(entradas_contextuais(), enviados, strict=True):
            self.assertEqual(payload['temperature'], 0)
            self.assertEqual(payload['reasoning_effort'], 'none')
            self.assertEqual(payload['model'], 'gpt-6-luna')
            funcao = payload['tools'][0]['function']
            self.assertTrue(funcao['strict'])
            propriedades = funcao['parameters']['properties']
            self.assertEqual('continua_assunto_anterior' in propriedades, bool(caso['pendencia']))
            self.assertEqual('referencias_contextuais' in propriedades, braco == 'C')
