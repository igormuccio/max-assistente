import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from preparar_experimento_b import DecisaoMinima, classificar, parse_textual, plano, prompt, resumir


class TestExperimentoB(unittest.TestCase):
    def test_polaridade_e_estriteza_textual(self):
        self.assertIs(parse_textual(' SIM\n'), True)
        self.assertIs(parse_textual('NÃO'), False)
        for invalida in ['sim', 'NAO', 'NÃO.', 'SIM e NÃO', 'SIM\nMotivo', '`SIM`', []]:
            with self.subTest(invalida=invalida), self.assertRaises(ValueError):
                parse_textual(invalida)

    def test_schema_so_aceita_booleano_e_nao_aceita_campos_extras(self):
        schema = convert_to_openai_tool(DecisaoMinima, strict=True)['function']['parameters']
        self.assertEqual(schema['properties'], {'informacao_suficiente': {'type': 'boolean'}})
        self.assertEqual(schema['required'], ['informacao_suficiente'])
        self.assertFalse(schema['additionalProperties'])
        for dados in [{'informacao_suficiente': 'false'}, {'informacao_suficiente': False, 'extra': 1}, {}]:
            with self.subTest(dados=dados), self.assertRaises(ValidationError):
                DecisaoMinima.model_validate(dados)

    def test_entrada_e_regras_iguais_entre_bracos(self):
        a = prompt('A', 'A XYZ atende ao sábado?')
        b = prompt('B', 'A XYZ atende ao sábado?')
        regras_a, contrato_a, entrada_a = a.rsplit('\n\n', 2)
        regras_b, contrato_b, entrada_b = b.rsplit('\n\n', 2)
        self.assertEqual(regras_a, regras_b)
        self.assertEqual(entrada_a, entrada_b)
        self.assertNotEqual(contrato_a, contrato_b)

    def test_respostas_mockadas_usam_uma_chamada_e_preservam_metadados(self):
        for braco, decisao in [('A', True), ('B', False), ('B', None)]:
            with self.subTest(braco=braco, decisao=decisao):
                modelo = Mock()
                raw = SimpleNamespace(content='SIM',
                                      response_metadata={'model_name': 'snapshot', 'system_fingerprint': 'fp'},
                                      usage_metadata={'input_tokens': 10, 'output_tokens': 2})
                modelo.invoke.return_value = raw
                chamada = modelo.with_structured_output.return_value.invoke
                chamada.return_value = {
                    'raw': raw, 'parsed': DecisaoMinima(informacao_suficiente=False) if decisao is False else None,
                    'parsing_error': ValueError() if decisao is None else None,
                }
                linha = classificar(braco, modelo, 'entrada')
                self.assertIs(linha['decisao'], decisao)
                self.assertEqual(linha['tokens_entrada'], 10)
                self.assertEqual(linha['fingerprint'], 'fp')
                self.assertEqual(modelo.invoke.call_count + chamada.call_count, 1)

    def test_pares_ordem_alternada_e_invalidas_no_denominador(self):
        itens = list(plano())
        self.assertEqual(len(itens), 400)
        for i in range(0, 400, 2):
            a, b = itens[i:i + 2]
            self.assertEqual(a['entrada'], b['entrada'])
            self.assertEqual(a['esperada'], b['esperada'])
            self.assertEqual((a['braco'], b['braco']), ('A', 'B') if a['repeticao'] % 2 else ('B', 'A'))
        registros = [l | {'decisao': l['esperada'], 'resultado': 'valida', 'chamadas': 1} for l in itens]
        registros[0].update(decisao=None, resultado='invalida')
        saida = resumir(registros)
        self.assertEqual(saida['bracos']['A']['planejadas'], 200)
        self.assertEqual(saida['bracos']['A']['acertos'], 199)
        self.assertEqual(saida['bracos']['A']['invalidas'], 1)
        self.assertEqual(saida['pares'], 200)
        self.assertEqual(saida['so_b'], 1)
        self.assertAlmostEqual(saida['delta_assertividade_pp'], .5)
        with self.assertRaisesRegex(ValueError, 'Relatório incompleto'):
            resumir(registros[:-1])

    def test_diagnostico_textual_nao_promove_saida_invalida(self):
        from executar_experimento_b import diagnosticar_texto

        for texto, esperado in [('SIM. Não falta a região.', True), ('**NÃO**', False), ('NAO', False)]:
            with self.subTest(texto=texto):
                self.assertEqual(diagnosticar_texto(texto), ('veredito_identificavel', esperado))
                with self.assertRaises(ValueError):
                    parse_textual(texto)
        self.assertEqual(diagnosticar_texto('SIM/NÃO'), ('vereditos_concorrentes', None))
        self.assertEqual(diagnosticar_texto(None), ('ausente', None))
