import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from threading import Barrier, Event, Lock
from time import monotonic, sleep

import httpx
from openai import OpenAI


def impedir_holdout(evento, args):
    if evento == 'open' and isinstance(args[0], (str, bytes)) and 'holdout_suficiencia' in str(args[0]):
        raise AssertionError('O diagnóstico tentou abrir o holdout')


sys.addaudithook(impedir_holdout)

from executar_diagnostico_medium import executar, ler_linhas, manifesto, plano, relatorio
from executar_experimento_v3 import manifesto as manifesto_v3


def resposta(req, *, entrada=815, saida=100, raciocinio=0, truncada=False):
    p = json.loads(req.content)
    f, = p['tools']
    dados = dict(informacao_suficiente=True, dados_faltantes=[],
                 descricao_outro=None, mensagem_esclarecimento=None)
    if 'continua_assunto_anterior' in f['parameters']['required']:
        dados['continua_assunto_anterior'] = True
    uso = dict(input_tokens=entrada, output_tokens=saida, total_tokens=entrada+saida,
               input_tokens_details={'cached_tokens': 0})
    if raciocinio is not None:
        uso['output_tokens_details'] = {'reasoning_tokens': raciocinio}
    return httpx.Response(200,json={
        'id': 'simulada', 'object': 'response', 'model': 'gpt-6-luna', 'created_at': 1,
        'status': 'incomplete' if truncada else 'completed', 'service_tier': 'default',
        'incomplete_details': {'reason': 'max_output_tokens'} if truncada else None,
        'output': [dict(type='function_call', name=f['name'], call_id='local',
                        arguments=json.dumps(dados), status='completed')],
        'usage': uso,
    })


class TestDiagnosticoMedium(unittest.TestCase):
    def coletar(self, path, simular):
        with httpx.Client(transport=httpx.MockTransport(simular), follow_redirects=False) as http:
            with OpenAI(api_key='mock', base_url='https://mock.local/v1', http_client=http) as cliente:
                return executar(path, cliente)

    def test_120_chamadas_payload_ordem_pareamento_e_custo(self):
        chamadas = []
        trava = Lock()
        barreira = Barrier(4)
        ativos = pico = 0

        def simular(req):
            nonlocal ativos, pico
            p = json.loads(req.content)
            esforco = p['reasoning']['effort']
            self.assertIn(esforco, ('none', 'medium'))
            self.assertEqual(req.url.path, '/v1/responses')
            self.assertNotIn('temperature', p)
            self.assertEqual(p['model'], 'gpt-6-luna')
            self.assertEqual(p['service_tier'], 'default')
            self.assertFalse(p['store'])
            self.assertFalse(p['parallel_tool_calls'])
            self.assertEqual(p['max_output_tokens'], 8192)
            self.assertEqual(req.extensions['timeout']['read'], 90)
            f, = p['tools']
            self.assertTrue(f['strict'])
            self.assertEqual(p['tool_choice'], {'type': 'function', 'name': f['name']})
            schema = f['parameters']
            self.assertEqual(set(schema['properties']['dados_faltantes']['items']['enum']),
                             {'tipo_destino', 'regiao', 'pais_destino', 'tempo_desde_pedido', 'outro'})
            self.assertFalse(schema['additionalProperties'])
            pendencia = 'continua_assunto_anterior' in schema['required']
            self.assertEqual(len(schema['required']), 5 if pendencia else 4)
            if pendencia:
                self.assertEqual(schema['properties']['continua_assunto_anterior'], {'type': 'boolean'})
            self.assertTrue(p['input'].startswith('Classifique a suficiência da entrada'))
            with trava:
                chamadas.append((esforco, pendencia, p['input']))
                numero = len(chamadas)
                ativos += 1
                pico = max(pico, ativos)
            if 5 <= numero <= 8:
                barreira.wait(timeout=5)
            with trava:
                ativos -= 1
            return resposta(req, raciocinio=(40 if esforco == 'medium' else None if numero == 1 else 0))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coleta'
            meta = self.coletar(path, simular)
            self.assertIsNone(meta['interrupcao'])
            self.assertEqual((len(chamadas), pico), (120, 4))
            self.assertEqual([(e,p) for e,p,_ in chamadas[:4]],
                             [('none', False), ('medium', False), ('medium', True), ('none', True)])
            self.assertEqual(chamadas[0][2], chamadas[1][2])
            self.assertEqual(chamadas[2][2], chamadas[3][2])
            linhas = ler_linhas(path/'registros.jsonl')
            self.assertIsNone(linhas[0]['tokens_raciocinio'])
            self.assertEqual(linhas[3]['tokens_raciocinio'], 0)
            pares = defaultdict(list)
            for r in linhas:
                pares[r['repeticao'],r['caso'],r['turno']].append(r)
            self.assertEqual(len(pares), 60)
            ordem = defaultdict(Counter)
            estratos = defaultdict(Counter)
            for (_, caso, turno), par in pares.items():
                self.assertEqual([r['posicao'] for r in par], [1, 2])
                bracos = tuple(r['braco'] for r in par)
                self.assertEqual(set(bracos), {'none', 'medium'})
                ordem[caso,turno][bracos] += 1
                estratos[par[0]['estrato']][bracos] += 1
            self.assertTrue(all(sorted(c.values())==[2,3] for c in ordem.values()))
            self.assertTrue(all(len(c)==2 and len(set(c.values()))==1 for c in estratos.values()))
            self.assertEqual(Counter(r['braco'] for r in linhas), {'none':60,'medium':60})
            self.assertEqual(meta['uso'], {'tokens_entrada':97800,'tokens_saida':12000})
            x = relatorio(path)
            self.assertEqual(x['bracos']['medium']['tokens_raciocinio'], 2400)
            self.assertEqual(x['bracos']['none']['tokens_raciocinio_observacoes'], 59)
            self.assertFalse(x['triagem_experimental']['raciocinio_adicional_observavel'])
            for arm in x['bracos'].values():
                self.assertAlmostEqual(arm['custo_estimado_usd'], .00789)
                self.assertEqual(arm['latencias_medidas'], 60)
            (path/'fichas_cegas.json').write_text('[{}]')
            with self.assertRaisesRegex(ValueError, 'congelados'):
                relatorio(path)

    def test_incompatibilidade_na_verificacao_inicial_sem_retry(self):
        chamadas = []
        def simular(req):
            chamadas.append(req)
            if len(chamadas) == 2:
                return httpx.Response(400, json={'error': {'message': 'segredo sintético'}})
            return resposta(req)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'erro'
            meta = self.coletar(path, simular)
            self.assertEqual((len(chamadas),meta['admitidas']), (2,2))
            self.assertEqual(meta['interrupcao'], 'falha_tecnica')
            self.assertNotIn('segredo sintético',(path/'registros.jsonl').read_text())

    def test_dois_truncamentos_no_mesmo_braco(self):
        chamadas = []
        def simular(req):
            esforco = json.loads(req.content)['reasoning']['effort']
            chamadas.append(esforco)
            return resposta(req, saida=8192 if esforco=='medium' else 100,
                            truncada=esforco=='medium')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'teto'
            meta = self.coletar(path, simular)
            self.assertEqual(chamadas, ['none','medium','medium'])
            self.assertEqual(meta['interrupcao'],'dois_truncamentos_medium')
            self.assertEqual(meta['truncamentos'],{'medium':2})
            self.assertEqual([r['resultado'] for r in ler_linhas(path/'registros.jsonl')],
                             ['valida','estrutural','estrutural'])

    def test_reservas_com_preservacao_das_tres_admitidas(self):
        for campo in ('tokens_entrada','tokens_saida'):
            trava, barreira, primeira = Lock(), Barrier(4), Event()
            chamadas = 0
            with self.subTest(campo=campo), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp)/'reserva'
                def simular(req):
                    nonlocal chamadas
                    with trava:
                        chamadas += 1
                        n = chamadas
                    if n <= 4:
                        return resposta(req)
                    barreira.wait(timeout=5)
                    if n == 5:
                        primeira.set()
                        return resposta(req, entrada=120000 if campo=='tokens_entrada' else 815,
                                        saida=300000 if campo=='tokens_saida' else 100)
                    self.assertTrue(primeira.wait(5))
                    prazo = monotonic()+5
                    while len((path/'registros.jsonl').read_text().splitlines()) < 5 and monotonic() < prazo:
                        sleep(.005)
                    return resposta(req)
                m = self.coletar(path, simular)
                self.assertEqual(m['interrupcao'], 'reserva_'+campo)
                self.assertEqual(chamadas, 8)
                self.assertEqual(len(ler_linhas(path/'registros.jsonl')), 8)
                with self.assertRaisesRegex(ValueError, 'incompleta'):
                    relatorio(path)

    def test_artefatos_historicos_e_criterios_preservados(self):
        for k,v in manifesto_v3().items():
            self.assertEqual(manifesto_cache[k],v)
        self.assertEqual(len(plano()),5)


manifesto_cache = manifesto()
