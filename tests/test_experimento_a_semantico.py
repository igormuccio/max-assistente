import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Lock
from time import sleep

import httpx
from pydantic import ValidationError


def sem_holdout(evento, args):
    if evento == 'open' and isinstance(args[0], (str, bytes)) and 'holdout_suficiencia' in str(args[0]):
        raise AssertionError('Acesso ao holdout')


sys.addaudithook(sem_holdout)

from alternativa_a import DecisaoASemPendencia, DecisaoAComPendencia, Requisito, PerdaConversao, converter
from executar_experimento_a_semantico import executar, manifesto, plano, relatorio, ler_linhas
from diagnostico_alternativa_a import atributos, texto_postagem


def req(fato, aspecto=None, rotulo=None):
    return dict(fato=fato, aspecto=aspecto, rotulo_outro=rotulo)


def saida_a(requisitos, mensagem='Quando foi postado?'):
    return dict(informacao_suficiente=False, requisitos=requisitos, mensagem_esclarecimento=mensagem)


def responder(payload, *, campos=None, entrada=800):
    f, = payload['tools']
    schema = f['function']
    nomes = set(schema['parameters']['required'])
    if campos is None:
        campos = dict(informacao_suficiente=True, mensagem_esclarecimento=None)
        campos.update(requisitos=[] if 'requisitos' in nomes else None)
        if 'requisitos' not in nomes:
            del campos['requisitos']
            campos.update(dados_faltantes=[], descricao_outro=None)
        if 'continua_assunto_anterior' in nomes:
            campos['continua_assunto_anterior'] = True
    return httpx.Response(200, json={'model':'gpt-6-luna','choices':[{
        'index':0, 'finish_reason':'tool_calls', 'message':{'role':'assistant','tool_calls':[
            {'id':'mock','type':'function','function':{'name':schema['name'],'arguments':json.dumps(campos)}}]}}],
        'usage':dict(prompt_tokens=entrada,completion_tokens=70,total_tokens=entrada+70,
                     prompt_tokens_details={'cached_tokens':0},completion_tokens_details={'reasoning_tokens':0})})


@contextmanager
def destino():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)/'coleta'


def coletar(path, mock):
    return executar(path, 'mock', transporte=httpx.MockTransport(mock), base_url='https://mock.local/v1')


class TestAlternativaA(unittest.TestCase):
    def test_todas_as_combinacoes(self):
        validas = {'tipo_destino': {None}, 'regiao': {None}, 'pais_destino': {None},
                   'confirmacao_formal_extravio': {'existencia'},
                   'confirmacao_postagem': {'existencia','marco_temporal','existencia_e_marco_condicional'},
                   'outro': {None,'existencia','marco_temporal','existencia_e_marco_condicional'}}
        for fato, aspectos in validas.items():
            for aspecto in {None, 'existencia','marco_temporal','existencia_e_marco_condicional'}:
                for rotulo in (None, 'estado do despacho'):
                    esperado = aspecto in aspectos and (rotulo is not None) == (fato == 'outro')
                    with self.subTest(fato=fato, aspecto=aspecto, rotulo=rotulo):
                        if esperado:
                            Requisito.model_validate(req(fato, aspecto, rotulo))
                        else:
                            with self.assertRaises(ValidationError):
                                Requisito.model_validate(req(fato, aspecto, rotulo))

    def test_continuidade_coerencia_e_perda(self):
        campos = saida_a([req('confirmacao_postagem','existencia_e_marco_condicional')],
                         'Já houve confirmação de postagem? Se sim, quando?')
        a = DecisaoASemPendencia.model_validate(campos)
        interno = converter(a, False)
        self.assertIsNone(interno.continua_assunto_anterior)
        self.assertEqual(interno.dados_faltantes, ['confirmacao_postagem'])
        self.assertEqual(interno.mensagem_esclarecimento, campos['mensagem_esclarecimento'])
        self.assertEqual(a.requisitos[0].aspecto, 'existencia_e_marco_condicional')
        self.assertEqual(texto_postagem(interno.mensagem_esclarecimento), 'existencia_e_marco_condicional')
        for v in (False, True):
            b = DecisaoAComPendencia.model_validate(campos | {'continua_assunto_anterior': v})
            self.assertIs(converter(b, True).continua_assunto_anterior, v)
        for v in (None, 'true', 1):
            with self.assertRaises(ValidationError):
                DecisaoAComPendencia.model_validate(campos | {'continua_assunto_anterior':v})
        for alt in (dict(informacao_suficiente=True), dict(requisitos=[]), dict(mensagem_esclarecimento=' '),
                    dict(requisitos=[req('confirmacao_postagem','existencia'),req('confirmacao_postagem','marco_temporal')])):
            with self.assertRaises(ValidationError):
                DecisaoASemPendencia.model_validate(campos | alt)

    def test_colisao_outro_e_preservacao(self):
        for lista in ([req('outro','existencia','despacho'),req('outro','marco_temporal','recebimento')],
                      [req('confirmacao_formal_extravio','existencia'),req('outro',None,'meio do reembolso')]):
            a = DecisaoASemPendencia.model_validate(saida_a(lista))
            with self.assertRaisesRegex(PerdaConversao,'colisao_outro'):
                converter(a, False)
            self.assertEqual(len(a.requisitos), 2)
        a = DecisaoASemPendencia.model_validate(saida_a([req('outro','marco_temporal','aprovação do reembolso')]))
        self.assertEqual(converter(a,False).descricao_outro,'aprovação do reembolso')

    def test_evidencia_independente_e_privacidade(self):
        turno = dict(aspectos_postagem=['marco'])
        meta = dict(fatos_aceitos=[['confirmacao_postagem']],aspectos_postagem_aceitos=['marco_temporal'])
        a = DecisaoASemPendencia.model_validate(saida_a(
            [req('confirmacao_postagem','existencia_e_marco_condicional')],
            'Já houve confirmação de postagem? Se sim, quando? token: segredo-sintetico'))
        d = atributos({},turno,meta,a)
        self.assertFalse(d['fato_incorreto'])
        self.assertTrue(d['aspecto_incorreto'])
        self.assertTrue(d['dependencia_incorreta'])
        self.assertNotIn('segredo-sintetico',json.dumps(d))
        errado=DecisaoASemPendencia.model_validate(saida_a([req('regiao')],'Quando foi postado?'))
        d=atributos({},turno,meta,errado)
        self.assertTrue(d['fato_incorreto'])
        self.assertTrue(d['mensagem_incoerente'])
        self.assertEqual(d['mensagem_sanitizada'],'Quando foi postado?')
        self.assertTrue(d['mensagem_adequada_ao_requisito_esperado'])

    def test_600_simuladas_e_protocolo(self):
        lock,barreira=Lock(),Barrier(4)
        pico=ativos=chamadas=0
        formas=Counter()
        injecoes=Counter()
        def mock(request):
            nonlocal pico,ativos,chamadas
            p=json.loads(request.content)
            self.assertEqual(request.url.path,'/v1/chat/completions')
            self.assertEqual(request.extensions['timeout']['read'],45)
            self.assertEqual((p['reasoning_effort'], p['temperature'], p['max_completion_tokens']),('none',0,1024))
            f=p['tools'][0]['function']
            self.assertTrue(f['strict'])
            campos=set(f['parameters']['required'])
            with lock:
                chamadas+=1; n=chamadas
                ativos+=1; pico=max(pico,ativos)
                formas['a' if 'requisitos' in campos else 'v2',len(campos)]+=1
                injecao = 0
                if 'requisitos' in campos and 'continua_assunto_anterior' not in campos:
                    injecoes['a'] += 1
                    injecao = injecoes['a']
            if n<=4:
                barreira.wait(timeout=5)
            sleep(.001)
            with lock:
                ativos-=1
            if injecao == 1:
                return responder(p, campos=saida_a([
                    req('outro','existencia','despacho'), req('outro','marco_temporal','recebimento')
                ], 'Qual é a região?'))
            if injecao == 2:
                return responder(p, campos=saida_a([req('regiao','existencia')], 'Qual é a região?'))
            return responder(p)
        with destino() as path:
            m=coletar(path,mock)
            self.assertIsNone(m['interrupcao'])
            self.assertEqual(m['requisicoes'],{'regressao':480,'controles':120})
            self.assertEqual((chamadas,pico),(600,4))
            self.assertEqual(formas,{('a',3):260,('a',4):40,('v2',4):260,('v2',5):40})
            pares=defaultdict(list)
            for r in ler_linhas(path/'registros.jsonl'):
                pares[r['bloco'],r['caso'],r['turno'],r['repeticao']].append(r['braco'])
            self.assertEqual(len(pares),300)
            ordens=defaultdict(Counter)
            for (b,c,t,_),o in pares.items():
                self.assertEqual(sorted(o),['a','v2'])
                ordens[b,c,t][tuple(o)]+=1
            self.assertTrue(all(sorted(c.values())==[5,5] for c in ordens.values()))
            x=relatorio(path)
            self.assertEqual(x['regressao']['a']['camadas']['transporte_valido'],239)
            self.assertEqual(x['regressao']['a']['camadas']['conversao_admissivel'],238)
            self.assertEqual(x['regressao']['a']['camadas']['perda_impeditiva'],1)
            self.assertEqual(x['regressao']['a']['invalida']['n'],1)
            linhas = ler_linhas(path/'registros.jsonl')
            perda, = [r for r in linhas if r['resultado']=='conversao']
            self.assertEqual(perda['erro_conversao'],'colisao_outro_interno')
            self.assertNotIn('saida',perda)
            self.assertEqual(len(perda['diagnostico_auxiliar']['requisitos']),2)
            invalida, = [r for r in linhas if r['resultado']=='estrutural']
            self.assertEqual(invalida['diagnostico']['regras'],['geografia_com_aspecto'])
            self.assertFalse(x['atende_avanco_automatico'])
            self.assertEqual(m['artefatos'],manifesto())

    def test_paradas_e_preservacao_das_admitidas(self):
        for motivo in ('falha_tecnica','reserva_entrada'):
            trava,barreira=Lock(),Barrier(4)
            chamadas=0
            def mock(request):
                nonlocal chamadas
                with trava:
                    chamadas+=1; n=chamadas
                barreira.wait(timeout=5)
                if n==1:
                    if motivo=='falha_tecnica':
                        return httpx.Response(429,json={'error':{'message':'segredo-sintetico'}})
                    return responder(json.loads(request.content),entrada=550_000)
                sleep(.04)
                return responder(json.loads(request.content))
            with self.subTest(motivo=motivo), destino() as path:
                meta=coletar(path,mock)
                self.assertEqual(meta['interrupcao'],motivo)
                self.assertEqual(chamadas,4)
                self.assertEqual(len(ler_linhas(path/'registros.jsonl')),4)
                self.assertNotIn('segredo-sintetico',(path/'registros.jsonl').read_text())
