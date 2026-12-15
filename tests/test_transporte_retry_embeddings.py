import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from executar_bateria_transferencia_integrada import InterromperColeta, base
from transporte_retry_embeddings import MedidorProvisionado, enviar_com_retry_503, transporte_medido, provisao_luna


class TestRetryEmbeddings(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pasta = Path(tmp.name)
        self.m = MedidorProvisionado(self.pasta)
        self.m.contexto = {'braco': 'A', 'etapa': 'retrieval'}
        limites = patch.object(base, 'LIMITES', {'chat': 850, 'embeddings': 650})
        limites.start()
        self.addCleanup(limites.stop)

    def req(self, endpoint='embeddings', n=25):
        payload = (dict(model='text-embedding-ada-002', input=[list(range(n))])
                   if endpoint == 'embeddings' else dict(model='gpt-6-luna', messages=[]))
        return httpx.Request('POST', f'https://api.openai.com/v1/{endpoint}', json=payload)

    def registros(self, nome):
        return [json.loads(l) for l in (self.pasta / f'{nome}.jsonl').read_text().splitlines()]

    def executar(self, resposta, *, request=None):
        req = self.req() if request is None else request
        self.m.enviar(req)
        ativos = []
        def provedor(p):
            ativos.append(p.content)
            return resposta(p)
        return enviar_com_retry_503(self.m, provedor, req), ativos

    def test_recuperacao_e_provisao_individual_iguais_nos_bracos(self):
        for i, braco in enumerate('ABC'):
            self.m.contexto['braco'] = braco
            erro = httpx.Response(503, text='falha simulada')
            sucesso = lambda r: httpx.Response(200, request=r, json={
                'model': 'text-embedding-ada-002-v2',
                'data': [{'index': 0, 'embedding': [0.] * 1536}],
                'usage': {'prompt_tokens': 25}})
            fn = Mock(side_effect=[erro, sucesso(self.req())])
            req = self.req()
            resp, corpos = self.executar(fn, request=req)
            self.assertEqual(corpos, [req.content, req.content])
            resp.request = req
            self.m.receber(resp)
            self.assertEqual(self.m.contagens['embeddings'], 87+2*i)
        r = self.registros('respostas')
        self.assertEqual(len(r), 6)
        self.assertEqual([x['consumo'] for x in r], ['desconhecido','confirmado']*3)
        self.assertEqual([x['retry_de'] for x in r], [None,86,None,88,None,90])
        self.assertEqual(self.m.provisao_pendente, Decimal('0.01762020'))
        self.assertAlmostEqual(self.m.usd, .01097522)

    def test_hooks_httpx_fecha_cada_envio_uma_vez(self):
        def sucesso(_):
            return httpx.Response(200, json={'model': 'text-embedding-ada-002-v2',
                'data': [{'index': 0, 'embedding': [0.] * 1536}],
                'usage': {'prompt_tokens': 25}})
        fn = Mock(side_effect=[httpx.Response(503), sucesso(None)])
        requisicao = self.req()
        with httpx.Client(transport=transporte_medido(self.m, fn),
                          event_hooks={'request': [self.m.enviar], 'response': [self.m.receber]}) as http:
            retorno = http.send(requisicao)
        self.assertEqual(retorno.status_code, 200)
        self.assertIsNone(self.m.em_voo)
        self.assertEqual([r['envio'] for r in self.registros('envios')], [86,87])
        self.assertEqual([r['envio'] for r in self.registros('respostas')], [86,87])

    def test_falha_persistente_encerra_apos_dois(self):
        fn = Mock(side_effect=[httpx.Response(503), httpx.Response(503)])
        with self.assertRaisesRegex(InterromperColeta, 'http_503_persistente'):
            self.executar(fn)
        self.assertEqual(fn.call_count, 2)
        self.assertEqual(len(self.registros('respostas')), 2)

    def test_veto_encerra_apos_primeiro(self):
        fn = Mock(return_value=httpx.Response(503, headers={'x-should-retry':'false'}))
        with self.assertRaisesRegex(InterromperColeta, 'http_503_sem_retry'):
            self.executar(fn)
        fn.assert_called_once()

    def test_provisao_pode_bloquear_retry(self):
        self.m.usd = float(Decimal('.25') - self.m.provisao_pendente - Decimal('.000003'))
        fn = Mock(return_value=httpx.Response(503))
        with self.assertRaisesRegex(InterromperColeta, 'reserva_com_provisoes'):
            self.executar(fn)
        fn.assert_called_once()

    def test_limite_cumulativo_pode_bloquear_retry(self):
        self.m.contagens['embeddings'] = 649
        fn = Mock(return_value=httpx.Response(503))
        with self.assertRaisesRegex(InterromperColeta, 'limite_transporte'):
            self.executar(fn)
        fn.assert_called_once()
        self.assertEqual(self.m.contagens['embeddings'], 650)

    def test_chat_sem_limite_nao_chega_ao_transporte(self):
        fn = Mock()
        with self.assertRaisesRegex(InterromperColeta, 'limite_financeiro_indeterminado'):
            self.executar(fn, request=self.req('chat/completions'))
        fn.assert_not_called()
        self.assertEqual(self.m.contagens['chat'], 86)

    def test_limite_cumulativo_de_chat(self):
        self.m.limite_chat = lambda _: Decimal('.01')
        self.m.contagens['chat'] = 850
        fn = Mock()
        with self.assertRaisesRegex(InterromperColeta, 'limite_transporte'):
            self.executar(fn, request=self.req('chat/completions'))
        fn.assert_not_called()

    def test_provisao_luna_reproduz_criterio_historico_e_respeita_teto_explicito(self):
        encoding = Mock()
        encoding.encode_ordinary.return_value = [0] * 2374
        payload = {'model': 'gpt-6-luna', 'messages': []}
        self.assertEqual(provisao_luna(payload, encoding), Decimal('0.01679360'))
        self.assertEqual(provisao_luna(dict(payload, max_completion_tokens=768), encoding),
                         Decimal('0.00079360'))
        self.assertEqual(payload, {'model': 'gpt-6-luna', 'messages': []})

    def test_chat_com_provisao_valida_e_confirmacao_sem_soma_dupla(self):
        self.m.limite_chat = lambda payload: provisao_luna(payload, self.m.tokens)
        req = self.req('chat/completions')
        original = req.content
        fn = Mock(side_effect=lambda req: httpx.Response(200, request=req,
            json={'usage': {'prompt_tokens': 100, 'completion_tokens': 20},
                  'choices': []}))
        resposta, enviados = self.executar(fn, request=req)
        self.m.receber(resposta)
        self.assertEqual(enviados, [original])
        self.assertEqual(self.m.provisao_pendente, Decimal('0.01761270'))
        self.assertAlmostEqual(self.m.usd, 0.01098772)
        self.assertEqual(self.registros('respostas')[0]['consumo'], 'confirmado')

    def test_stream_incompleto_continua_terminal(self):
        self.m.limite_chat = lambda _: Decimal('.01')
        fn = Mock(side_effect=lambda req: httpx.Response(200, request=req,
            content=b'data: {"choices":[]}\n\n', headers={'content-type':'text/event-stream'}))
        resp, _ = self.executar(fn, request=self.req('chat/completions'))
        self.m.receber(resp)
        self.assertEqual(self.m.parada, 'stream_incompleto')
        self.assertEqual(self.m.provisao_pendente, Decimal('0.02761270'))
        with self.assertRaisesRegex(InterromperColeta, 'stream_incompleto'):
            self.m.enviar(self.req())
        fn.assert_called_once()
