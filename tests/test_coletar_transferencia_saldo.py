import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import httpx

import coletar_transferencia_saldo as novo
from medidor_transferencia_decimal import receber_decimal


class TestSaldoRetomada(unittest.TestCase):
    def chamar(self, m, endpoint='chat/completions', *, falhar=False):
        if endpoint == 'chat/completions':
            dados = {'model': 'gpt-6-luna', 'messages': []}
        else:
            dados = {'model': 'text-embedding-ada-002', 'input': [[1, 2]]}
        req = httpx.Request('POST', f'https://api.openai.com/v1/{endpoint}', json=dados)
        m.enviar(req)
        resposta = (httpx.Response(200, request=req, headers={'content-type':'text/event-stream'},
                    content=b'data: {"choices":[]}\n\n') if falhar else
                    httpx.Response(200, request=req, json={'usage':{'prompt_tokens':1,'completion_tokens':0}}))
        receber_decimal(m, resposta)

    def medidor(self, pasta, saldo):
        m = novo.MedidorSaldo(pasta, limite_chat=lambda _:Decimal('0.01'))
        self.assertFalse(m.contagens)
        # Mesmo caminho da rodada hospedeira.
        m.contagens.update(saldo['envios'])
        m.usd = Decimal(saldo['usd_conhecido'])
        m.provisao_pendente = Decimal(saldo['provisao_pendente_usd'])
        m.desconhecidos = saldo['consumo_desconhecido']
        return m

    def test_interrupcao_e_retomada_reconciliam_medidor_e_trilha(self):
        agenda = [(dict(rep=2, caso=f't{i}'), 'A', []) for i in range(3)]
        chamadas = []
        def rodar(pasta, sufixo, saldo):
            pasta.mkdir()
            m = self.medidor(pasta, saldo)
            chamadas.append([novo.anterior.chave_agenda(i) for i in sufixo])
            primeira = len(chamadas)==1
            terminados = sufixo[:1] if primeira else sufixo
            for item in terminados:
                r, a, _ = item
                m.contexto = dict(braco=a, roteiro=r['caso'], repeticao=r['rep'], turno=1, etapa='geracao')
                self.chamar(m)
                m.salvar('atendimentos.jsonl', m.contexto)
            if primeira:
                r, a, _ = sufixo[1]
                m.contexto = dict(braco=a, roteiro=r['caso'], repeticao=r['rep'], turno=1, etapa='geracao')
                self.chamar(m, falhar=True)
                m.salvar('eventos.jsonl', dict(m.contexto, parada=m.parada))
            return dict(envios=dict(m.contagens), usd_conhecido=str(m.usd), parada=m.parada,
                   provisao_pendente_usd=str(m.provisao_pendente), consumo_desconhecido=m.desconhecidos,
                   atendimentos={'A':len(terminados)})
        with tempfile.TemporaryDirectory() as d, patch.object(novo.anterior,'verificar_segmento',novo.verificar_segmento):
            pasta = Path(d)/'saida'
            r = novo.anterior.controlar(pasta, agenda, rodar, novo.SALDO, set())
            self.assertEqual([[t[0] for t in c] for c in chamadas], [['t0','t1','t2'],['t1','t2']])
            self.assertEqual(r['novos_atendimentos'], 3)
            final = json.loads((pasta/'consolidado.json').read_text())['passos'][-1]['acumulado']
            self.assertEqual(final['envios'], {'chat':392,'embeddings':278})
            self.assertEqual(final['usd_conhecido'], '0.06100182')
            self.assertEqual(final['provisao_pendente_usd'], '0.04451060')
            e = [r for p in sorted(pasta.glob('segmento_*')) for r in novo.anterior.linhas(p,'envios')]
            self.assertEqual([r['envio'] for r in e], [475,476,477,478])
            self.assertEqual([r['envio_logico'] for r in e], [389,390,391,392])

    def test_limites_usam_quantidade_real_sem_o_offset(self):
        for endpoint, tipo, teto in [('chat/completions','chat',850),('embeddings','embeddings',650)]:
            with self.subTest(tipo=tipo), tempfile.TemporaryDirectory() as d:
                m = self.medidor(Path(d), novo.SALDO)
                m.contagens[tipo] = teto-1
                m.contexto = dict(braco='A', etapa='inicializacao')
                with patch.object(novo.ex.base,'LIMITES',{'chat':850,'embeddings':650}):
                    self.chamar(m, endpoint)
                    self.assertEqual(m.contagens[tipo], teto)
                    with self.assertRaisesRegex(novo.ex.InterromperColeta,'limite_transporte'):
                        self.chamar(m, endpoint)
                self.assertEqual([r['envio'] for r in novo.anterior.linhas(Path(d),'envios')], [teto+86])

    def test_reserva_cumulativa_nega_antes_de_enviar(self):
        with tempfile.TemporaryDirectory() as d:
            m = self.medidor(Path(d), novo.SALDO)
            m.usd = Decimal('0.21')
            with self.assertRaisesRegex(novo.ex.InterromperColeta,'reserva_com_provisoes'):
                self.chamar(m)
            self.assertEqual(dict(m.contagens), novo.SALDO['envios'])
            self.assertEqual(novo.anterior.linhas(Path(d),'envios'), [])
