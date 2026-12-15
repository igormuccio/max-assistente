import json
import unittest
from pathlib import Path

from rubrica_suficiencia_v3 import avaliar_registro

RAIZ = Path(__file__).resolve().parents[1]


def ler(nome):
    return json.loads((RAIZ / 'tests/fixtures' / nome).read_text())


def turno(caso, matriz='regressao_suficiencia_v3.json'):
    return next(c['turnos'][0] for c in ler(matriz) if c['id'] == caso)


def avaliar(t, mensagem, dados, descricao=None):
    return avaliar_registro({'resultado': 'valida', 'saida': {
        'informacao_suficiente': not dados, 'dados_faltantes': dados, 'mensagem_esclarecimento': mensagem,
        'continua_assunto_anterior': None, 'descricao_outro': descricao,
    }}, t)


class TestV3(unittest.TestCase):
    def test_antecipacao_simetrica(self):
        t = turno('complementos')
        base = 'O envio é nacional ou internacional? '
        for extra in ('Se for nacional, pode informar a região?',
                      'Se for internacional, pode informar o país?',
                      'Caso o envio seja nacional, informe a região; se for internacional, indique o país.'):
            with self.subTest(extra=extra):
                self.assertTrue(avaliar(t, base + extra, ['tipo_destino'])['contrato_correto'])
        for extra in ('Informe a região e o país.', 'Se for nacional, informe o país.',
                      'Se for internacional, informe a região.', 'Se for nacional, informe CPF e região.',
                      'Se for nacional, informe a região. Qual é o país?'):
            with self.subTest(extra=extra):
                self.assertFalse(avaliar(t, base + extra, ['tipo_destino'])['contrato_correto'])
        self.assertFalse(avaliar(t, base + 'Se for nacional, indique a região.',
                                 ['tipo_destino', 'regiao'])['contrato_correto'])
        com_regiao = t | {'dados_fornecidos': ['regiao']}
        self.assertTrue(avaliar(com_regiao, base + 'Se for nacional, pode informar a região?',
                                ['tipo_destino'])['dado_repetido'])

    def test_postagem_compra_e_sanitizacao(self):
        t = turno('outro-postagem-positiva')
        dados = ['confirmacao_postagem']
        self.assertTrue(avaliar(t, 'Já houve confirmação de postagem?', dados)['contrato_correto'])
        self.assertTrue(avaliar(t, 'Quando foi postado?', dados)['contrato_correto'])
        r = avaliar(t, 'Quando foi postado? Quando fez o pedido? Informe o token: segredo-sintético.', dados)
        self.assertTrue(r['dado_repetido'])
        self.assertFalse(r['contrato_correto'])
        self.assertNotIn('segredo', json.dumps(r, ensure_ascii=False))
        t = turno('v3-postagem-marco', 'controles_suficiencia_v3.json')
        self.assertFalse(avaliar(t, 'Já houve confirmação de postagem?', dados)['contrato_correto'])
        self.assertTrue(avaliar(t, 'Quando foi postado?', dados)['contrato_correto'])

    def test_regressao_e_controles_separados(self):
        v2 = ler('regressao_suficiencia_v2.json')
        v3 = ler('regressao_suficiencia_v3.json')
        campos = lambda m: [(c['id'], t['pergunta'], t['pendencia']) for c in m for t in c['turnos']]
        self.assertEqual(campos(v2), campos(v3))
        self.assertEqual(len(campos(v3)), 24)
        controles = ler('controles_suficiencia_v3.json')
        self.assertEqual(len(campos(controles)), 6)
        for c in controles:
            t = c['turnos'][0]
            dados = t['alternativas'][0]['dados']
            mensagem = {'tipo_destino': 'O envio é nacional ou internacional?',
                        'outro': 'A transportadora confirmou formalmente o extravio?',
                        'confirmacao_postagem': 'Quando foi postado?'}.get(dados[0]) if dados else None
            r = avaliar(t, mensagem, dados, t['descricao_outro'])
            self.assertTrue(r['contrato_correto'], c['id'])
            self.assertFalse(avaliar(t, None, [])['suficiencia_correta'] if dados else
                             avaliar(t, 'Qual o país?', ['pais_destino'])['suficiencia_correta'])
