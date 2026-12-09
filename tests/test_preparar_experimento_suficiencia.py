import unittest
from unittest.mock import Mock

from preparar_experimento_suficiencia import BracoPromptV1, FIXTURES, carregar, conferir_cobertura, pontuar_turno, resumir


class TestPlanejamentoSuficiencia(unittest.TestCase):
    def test_conjuntos_tem_cobertura_e_sem_enunciados_reutilizados(self):
        a, b = carregar('A'), carregar('B')
        self.assertEqual((len(a), sum(len(c['turnos']) for c in a)), (20, 24))
        self.assertEqual((len(b), sum(len(c['turnos']) for c in b)), (24, 33))
        perguntas = lambda casos: {t['pergunta'] for c in casos for t in c['turnos']}
        self.assertFalse(perguntas(a) & perguntas(b))

    def test_adaptador_so_substitui_template_e_preserva_entrada_e_contrato(self):
        modelo = Mock()
        contrato = object()
        braco = BracoPromptV1(modelo).with_structured_output(contrato, strict=True)
        entrada = '{"pendencia": ["anterior"], "mensagem_atual": "agora"}'
        resposta = braco.invoke(f'prompt vigente\nEntrada: {entrada}')
        modelo.with_structured_output.assert_called_once_with(contrato, strict=True)
        estruturado = modelo.with_structured_output.return_value
        estruturado.invoke.assert_called_once_with(
            (FIXTURES / 'prompt_suficiencia_v1.txt').read_text().format(entrada=entrada)
        )
        self.assertIs(resposta, estruturado.invoke.return_value)

    def test_agregacao_mantem_falhas_no_denominador_e_mede_p95(self):
        base = dict(caso='x', categoria='prazo', repeticao=1, consulta_geral=True,
                    continuidade_aplicavel=True, chamadas=1)
        linhas = [
            base | dict(resultado='valida', suficiencia_correta=True,
                        contrato_correto=False, dado_repetido=True,
                        geral_bloqueada=False, continuidade_correta=True,
                        tokens_entrada=100, tokens_saida=10, latencia_ms=20),
            base | dict(resultado='estrutural', latencia_ms=50),
            base | dict(resultado='api', latencia_ms=30),
            base | dict(resultado='dependente', chamadas=0),
        ]
        medidas = resumir(linhas)
        self.assertEqual(medidas['suficiencia']['taxa'], .25)
        self.assertEqual(medidas['invalida']['taxa'], .5)
        self.assertEqual(medidas['geral_sem_saida_valida'], 3)
        self.assertEqual(medidas['latencia_p95_ms'], 50)
        self.assertEqual(medidas['chamadas'], 3)

    def test_cobertura_recusa_relatorio_parcial(self):
        with self.assertRaisesRegex(ValueError, 'Cobertura incompleta'):
            conferir_cobertura([dict(conjunto='A', repeticao=1, caso='seguro-original', turno=1)])

    def test_atraso_aceita_esclarecimentos_parciais_iguais_nos_dois_bracos(self):
        caso = next(c for c in carregar('A') if c['id'] == 'atraso-sem-dados')
        turno, = caso['turnos']
        self.assertFalse(turno['rubrica_turno']['resolucao_avaliavel'])
        self.assertFalse(turno['pendencia'])
        for braco in ['v1', 'v2']:
            for dados in [['regiao'], ['outro'], ['regiao', 'outro']]:
                with self.subTest(braco=braco, dados=dados):
                    saida = dict(informacao_suficiente=False, dados_faltantes=dados,
                                 continua_assunto_anterior=None)
                    ok = pontuar_turno(turno, saida, mensagem_coerente=True,
                                      descricao_coerente=True, dado_repetido=False)
                    medida = resumir([dict(ok, braco=braco, resultado='valida', repeticao=1,
                                          caso=caso['id'], categoria=caso['categoria'], consulta_geral=False,
                                          continuidade_aplicavel=False)])
                    self.assertEqual(medida['suficiencia']['taxa'], 1)
                    self.assertEqual(medida['contrato']['taxa'], 1)
                    self.assertEqual(medida['continuidade']['total'], 0)
                    for mensagem, repetido in [(True, True), (False, False)]:
                        falha = pontuar_turno(turno, saida, mensagem_coerente=mensagem,
                                             descricao_coerente=True, dado_repetido=repetido)
                        self.assertTrue(falha['suficiencia_correta'])
                        self.assertFalse(falha['contrato_correto'])
                    saida['dados_faltantes'] = [*dados, 'tempo_desde_pedido']
                    falha = pontuar_turno(turno, saida, mensagem_coerente=True,
                                         descricao_coerente=True, dado_repetido=False)
                    self.assertFalse(falha['contrato_correto'])
