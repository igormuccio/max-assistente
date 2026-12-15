import json
import os
import tempfile
import unittest
from base64 import b64encode
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import ssl
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from sqlalchemy import URL, create_engine

import executar_bateria_roteamento as bateria
from test_bateria_integrada_max import StreamFragmentado, resposta_sse


class ProvedorRoteamento:
    def __init__(self):
        self.indices = Counter()
        self.casos = {c['id']: c for _,c,_ in bateria.plano()}
        self.ativos = 0
        self.maximo = 0

    def __call__(self, req):
        self.ativos += 1
        self.maximo = max(self.maximo, self.ativos)
        try:
            return self.responder(req)
        finally:
            self.ativos -= 1

    def responder(self, req):
        envio = req.extensions['max_registro']
        corpo = json.loads(req.content)
        etapa, arm = envio['etapa'], envio['braco']
        if envio['tipo']=='embeddings':
            if etapa=='inicializacao':
                self.indices[arm]+=1
            vetor = [.5,.8660254] if etapa=='inicializacao' and self.indices[arm]>1 else [1.,0.]
            return httpx.Response(200,json=dict(model='text-embedding-ada-002-v2',
                data=[dict(index=i,embedding=vetor+[0.]*1534) for i in range(len(corpo['input']))],
                usage=dict(prompt_tokens=20,total_tokens=20)))

        caso = self.casos[envio['roteiro']]
        decisao = caso['decisao']
        msg = dict(role='assistant', content='')
        termino = 'stop'
        def ferramenta(nome, args):
            nonlocal termino
            termino = 'tool_calls'
            msg['tool_calls'] = [dict(id='mock-tool',type='function',
                function=dict(name=nome,arguments=json.dumps(args,ensure_ascii=False)))]

        if etapa=='suficiencia':
            funcao = corpo['tools'][0]['function']
            assert funcao['strict']
            props = funcao['parameters']['properties']
            insuficiente = decisao=='esclarecer'
            campos = dict(dados_faltantes=caso['dados'], descricao_outro=(
                'assunto a buscar' if caso['id']=='retomada-vaga' else 'marco da confirmação de postagem'
            ) if 'outro' in caso['dados'] else None,
                mensagem_esclarecimento=caso['candidata_mock'] if insuficiente else None)
            if 'decisao' in props:
                assert arm=='exp'
                campos.update(decisao=decisao,objeto_recuperacao=caso['objeto'])
            else:
                assert arm=='ref'
                campos['informacao_suficiente']=not insuficiente
            if 'continua_assunto_anterior' in props:
                campos['continua_assunto_anterior']=caso['continua']
            ferramenta(funcao['name'],campos)
        elif etapa=='decisao_tools':
            if decisao=='recuperar_relato':
                ferramenta('buscar_historico_anterior',{})
        elif etapa=='geracao':
            msg['content']=caso['candidata_mock']
        elif etapa=='grounding':
            msg['content']='Raciocínio: simulação.\nVeredito: NÃO'
        else:
            raise AssertionError(etapa)
        uso=dict(prompt_tokens=300,completion_tokens=35,total_tokens=335)
        meta=dict(id='mock',model='gpt-6-luna',created=1,object='chat.completion.chunk')
        if not corpo['stream']:
            return httpx.Response(200,json=dict(meta,choices=[
                dict(index=0,finish_reason=termino,message=msg)],usage=uso))
        assert corpo['stream_options']=={'include_usage':True}
        if msg.get('tool_calls'):
            msg['tool_calls'][0]['index']=0
        eventos=[dict(choices=[dict(index=0,delta=msg,finish_reason=None)]),
                 dict(choices=[dict(index=0,delta={},finish_reason=termino)]),
                 dict(choices=[],usage=uso)]
        return httpx.Response(200,stream=StreamFragmentado(resposta_sse(meta,eventos)),
                              headers={'content-type':'text/event-stream'})


class TestBateriaRoteamento(unittest.TestCase):
    def test_guarda_de_identidade_e_dimensao_dos_embeddings(self):
        for modelo, vetor, erro in (
            ('text-embedding-ada-002-v2', [0.]*1536, None),
            ('text-embedding-ada-002-v2', b64encode(bytes(1536*4)).decode(), None),
            ('text-embedding-ada-002', [0.]*1536, 'modelo_retornado_embeddings_divergente'),
            ('text-embedding-ada-002-v3', [0.]*1536, 'modelo_retornado_embeddings_divergente'),
            (None, [0.]*1536, 'modelo_retornado_embeddings_divergente'),
            ('text-embedding-ada-002-v2', [0.]*1535, 'dimensao_embeddings_divergente'),
            ('text-embedding-ada-002-v2', b64encode(bytes(1537*4)).decode(), 'dimensao_embeddings_divergente'),
        ):
            with self.subTest(modelo=modelo, erro=erro), tempfile.TemporaryDirectory() as d:
                coleta = bateria.ColetaRoteamento(Path(d))
                req = httpx.Request('POST', 'https://api.openai.com/v1/embeddings',
                                    json=dict(model='text-embedding-ada-002', input=['a','b']))
                coleta.enviar(req)
                r = httpx.Response(200, request=req, json=dict(model=modelo,
                    usage=dict(prompt_tokens=2, total_tokens=2),
                    data=[dict(index=i, embedding=vetor) for i in range(2)]))
                if erro:
                    with self.assertRaisesRegex(bateria.base.Parada, erro):
                        coleta.receber(r)
                    with self.assertRaises(bateria.base.Parada):
                        coleta.enviar(req)
                else:
                    coleta.receber(r)
                    self.assertIsNone(coleta.parada)
                registro, = [json.loads(l) for l in (Path(d)/'respostas.jsonl').read_text().splitlines()]
                self.assertEqual(registro['modelo_solicitado'], 'text-embedding-ada-002')
                self.assertEqual(registro['modelo_retornado'], modelo)
                self.assertEqual(registro['entrada'], 2)

    def test_rede_real_explicita_usa_proxy_e_preserva_tls(self):
        alvo = httpx.URL('https://api.openai.com/v1/embeddings')
        coleta = SimpleNamespace(enviar=lambda _: None, receber=lambda _: None)
        with (patch.dict(os.environ, {'HTTPS_PROXY': 'http://proxy.example.invalid:3128'}, clear=True),
              ExitStack() as stack):
            with self.assertRaises(ValueError):
                bateria._componentes(stack, coleta, 'mock', None, False)
            modelos, http = bateria._componentes(stack, coleta, 'mock', None, True)
            transporte = http._transport_for_url(alvo)
            self.assertIsNot(transporte, http._transport)
            contexto = transporte._pool._ssl_context
            self.assertEqual(contexto.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(contexto.check_hostname)
            self.assertEqual(transporte._pool._retries, 0)
            self.assertTrue(all(modelos[p].root_client.max_retries == 0 for p in (
                'llm_chat', 'llm_grounding', 'llm_verificador', 'llm_resumo')))
            self.assertEqual(bateria._embeddings('mock', http).max_retries, 0)
            self.assertEqual(http.event_hooks, {'request': [coleta.enviar], 'response': [coleta.receber]})
            simulado = httpx.MockTransport(lambda _: self.fail('nenhum envio esperado'))
            with self.assertRaises(ValueError):
                bateria._componentes(stack, coleta, 'mock', simulado, True)
            _, http_mock = bateria._componentes(stack, coleta, 'mock', simulado, False)
            self.assertIs(http_mock._transport_for_url(alvo), simulado)

    def test_sonda_embeddings_telemetria_e_sem_reenvio(self):
        for falha in (False, True):
            with self.subTest(falha=falha), tempfile.TemporaryDirectory() as d:
                chamadas = []
                def responder(req):
                    chamadas.append(req)
                    self.assertEqual(req.url.path, '/v1/embeddings')
                    self.assertEqual(json.loads(req.content)['input'], 'teste')
                    if falha:
                        raise httpx.ConnectError('simulado', request=req)
                    return httpx.Response(200, json=dict(model='text-embedding-ada-002',
                        data=[dict(index=0, embedding=[0.01]*1536)],
                        usage=dict(prompt_tokens=1, total_tokens=1)))
                resultado = bateria.verificar_conexao_embeddings(
                    Path(d)/'sonda', 'mock', transporte=httpx.MockTransport(responder))
                self.assertEqual(len(chamadas), 1)
                self.assertEqual(resultado['envios'], {'embeddings': 1})
                self.assertEqual(resultado['aprovada'], not falha)
                if falha:
                    self.assertEqual(resultado['erro'], 'APIConnectionError')
                    self.assertFalse(resultado['telemetria'])
                else:
                    self.assertEqual(resultado['dimensao'], 1536)
                    uso, = resultado['telemetria']
                    self.assertEqual((uso['http'], uso['entrada']), (200, 1))
                    self.assertAlmostEqual(uso['custo_usd'], .0000001, places=12)

    def test_manifesto_pareamento_e_rubrica(self):
        bateria.verificar_manifesto()
        agenda = bateria.plano()
        self.assertEqual(len(agenda),len({(n,x['id'],a) for n,x,a in agenda}))
        self.assertEqual(Counter(a for _,_,a in agenda[::2]),{'ref':15,'exp':15})
        self.assertEqual(Counter(x['decisao'] for _,x,a in agenda if a=='exp'),
                         {'recuperar_relato':9,'esclarecer':9,'responder':12})
        for i in range(0,len(agenda),2):
            self.assertEqual(agenda[i][:2],agenda[i+1][:2])

    def test_travas_e_parcial(self):
        with (tempfile.TemporaryDirectory() as d,
              patch.object(bateria.base, 'LIMITES', bateria.LIMITES),
              patch.object(bateria.base, 'RESERVA', bateria.RESERVA)):
            def novo():
                return httpx.Request('POST','https://api.openai.com/v1/chat/completions',
                                     json={'model':'gpt-6-luna'})
            for tipo, limite in bateria.LIMITES.items():
                with self.subTest(tipo=tipo):
                    coleta = bateria.base.Coleta(Path(d))
                    coleta.contagens[tipo] = limite
                    req = novo() if tipo=='chat' else httpx.Request(
                        'POST','https://api.openai.com/v1/embeddings',json={'model':'text-embedding-ada-002'})
                    with self.assertRaisesRegex(bateria.base.Parada,'limite_transporte'):
                        coleta.enviar(req)
                    self.assertEqual(coleta.contagens[tipo], limite)
            for custo, resposta, motivo in (
                (.07999, {'usage':{'prompt_tokens':1000,'completion_tokens':30}}, 'reserva_observacional'),
                (0., {}, 'uso_ausente'),
            ):
                coleta = bateria.base.Coleta(Path(d))
                coleta.usd = custo
                req = novo()
                coleta.enviar(req)
                coleta.receber(httpx.Response(200,request=req,json=resposta))
                with self.assertRaisesRegex(bateria.base.Parada,motivo):
                    coleta.enviar(novo())
                self.assertEqual(coleta.contagens['chat'],1)
            self.assertEqual(len((Path(d)/'respostas.jsonl').read_text().splitlines()),2)

    @unittest.skipUnless(os.getenv('MAX_ROTEAMENTO_SOCKET'), 'Socket PostgreSQL descartável obrigatório')
    def test_bateria_mock_completa(self):
        bancos = {name:create_engine(URL.create('postgresql+psycopg2',username='postgres',
                    database=name,query={'host':os.environ['MAX_ROTEAMENTO_SOCKET']}))
                  for name in ('ref','exp')}
        provedor=ProvedorRoteamento()
        try:
            with tempfile.TemporaryDirectory() as d:
                dir_=Path(d)/'coleta'
                final=bateria.executar(dir_,'mock',bancos,transporte=httpx.MockTransport(provedor))
                self.assertIsNone(final['interrupcao'], (final, (dir_/'eventos.jsonl').read_text() if final['interrupcao'] else ''))
                self.assertEqual(final['concluidos'],{'ref':30,'exp':30})
                self.assertEqual(provedor.maximo,1)
                def ler(n):
                    return [json.loads(l) for l in (dir_/(n+'.jsonl')).read_text().splitlines()]
                turnos=ler('turnos')
                self.assertEqual(len(turnos),60)
                self.assertEqual(len(ler('envios')),len(ler('respostas')))
                self.assertEqual(len(ler('classificacoes')),60)
                self.assertFalse(any(r['invalida'] for r in ler('classificacoes')))
                trilha=ler('trilha')
                self.assertEqual(sum('retorno_historico' in x for x in trilha),18)
                self.assertTrue(all(any(
                    y.get('id_pareado')==x['id_pareado'] and y['braco']==x['braco']
                    and y['etapa']=='geracao' and 'saida_modelo'in y for y in trilha)
                    for x in trilha if x['etapa']=='grounding' and 'entrada_modelo'in x))
                bateria.exportar_fichas_cegas(dir_)
                fichas = json.loads((dir_/'fichas_cegas.json').read_text())
                self.assertEqual(len(fichas),60)
                self.assertTrue(all('braco' not in ficha and 'id_pareado' not in ficha for ficha in fichas))
                self.assertTrue(any(f['candidata']=='###TRANSFER_HUMANO###' and not f['grounding']
                                    for f in fichas))
                print('simulação nominal',final)
        finally:
            for db in bancos.values():
                db.dispose()
