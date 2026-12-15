import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from coletar_transferencia_reinicio import INICIAL, controlar, chave_agenda
from medidor_transferencia_decimal import dumps_decimal


def itens(arm):
    return [(dict(caso='alvo', rep=1), arm, [dict(sessao=1, fala='Original')]),
            (dict(caso='seguinte', rep=1), arm, [dict(sessao=1, fala='Depois')])]


def simular(pasta, agenda, saldo, *, falha=None, custo='0.001', divergente=False):
    pasta.mkdir()
    arm = agenda[0][1]
    dados = [dict(roteiro=r['caso'], repeticao=r['rep'], braco=a) for r,a,_ in agenda]
    n = saldo['envios']['chat']+1
    e = dict(dados[0], tipo='chat', envio=n)
    r = dict(e, custo_usd=custo if falha is None else None, provisao_usd='0.015',
             http=200, etapa='geracao', turno=1, falha_telemetria=falha)
    with (pasta/'envios.jsonl').open('w') as f:
        f.write(json.dumps(e)+'\n')
    with (pasta/'respostas.jsonl').open('w') as f:
        f.write(json.dumps(r)+'\n')
    if falha:
        (pasta/'eventos.jsonl').write_text(json.dumps(dict(dados[0], turno=1, parada=falha))+'\n')
    else:
        (pasta/'atendimentos.jsonl').write_text(''.join(json.dumps(i)+'\n' for i in dados))
    return dict(
        atendimentos={} if falha else {arm: len(agenda)}, parada=falha,
        envios=dict(saldo['envios'], chat=n+int(divergente)),
        usd_conhecido=Decimal(saldo['usd_conhecido'])+(Decimal(0) if falha else Decimal(custo)),
        provisao_pendente_usd=Decimal(saldo['provisao_pendente_usd'])+(Decimal('.015') if falha else Decimal(0)),
        consumo_desconhecido=saldo['consumo_desconhecido']+int(bool(falha)),
    )


class TestRetomada(unittest.TestCase):
    def executar(self, arm, retornos, *, usados=None):
        passos = []
        def executar(pasta, agenda, saldo):
            passos.append((pasta, agenda, saldo))
            return simular(pasta, agenda, saldo, **retornos[len(passos)-1])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'saida'
            resultado = controlar(p, itens(arm), executar, INICIAL, usados or set())
            self.assertEqual(json.loads((p/'consolidado.json').read_text())['novos_atendimentos'],
                             resultado['novos_atendimentos'])
        return resultado, passos

    def test_regra_simetrica_e_reinicio_no_primeiro_turno(self):
        for arm in 'ABC':
            with self.subTest(arm=arm):
                r, p = self.executar(arm, [dict(falha='stream_incompleto'), {}])
                self.assertEqual(r['novos_atendimentos'], 2)
                self.assertEqual(p[0][1], p[1][1])
                self.assertNotEqual(p[0][0], p[1][0])
                self.assertEqual(p[1][2]['provisao_pendente_usd'], Decimal('0.04950870'))
                self.assertEqual(p[1][2]['envios']['chat'], 104)
                self.assertEqual(r['passos'][0]['novos_atendimentos'], 0)

    def test_segunda_falha_terminal(self):
        r, p = self.executar('B', [dict(falha='stream_incompleto')]*2)
        self.assertEqual(len(p), 2)
        self.assertEqual(r['novos_atendimentos'], 0)
        self.assertFalse(r['passos'][-1]['reinicio_autorizado'])

    def test_reinicio_ja_consumido_em_segmento_anterior(self):
        r, p = self.executar('B', [dict(falha='stream_incompleto')], usados={chave_agenda(itens('B')[0])})
        self.assertEqual(len(p), 1)
        self.assertFalse(r['passos'][0]['reinicio_autorizado'])

    def test_travas_nao_permitem_reinicio(self):
        for c in [dict(falha='reserva_com_provisoes'), dict(falha='violacao_persistencia'),
                  dict(falha='stream_incompleto', divergente=True), dict(falha='limite_transporte')]:
            r, p = self.executar('C', [c])
            self.assertEqual(len(p), 1)
            self.assertFalse(r['passos'][0]['reinicio_autorizado'])

    def test_serializacao_preserva_decimais(self):
        self.assertEqual(json.loads(dumps_decimal({'usd': Decimal('0.00030490')})),
                         {'usd':'0.00030490'})
