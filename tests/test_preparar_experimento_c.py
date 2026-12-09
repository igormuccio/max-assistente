import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from preparar_experimento_c import BRAÇOS, classificar, plano, prompt, resumir


class TestExperimentoC(unittest.TestCase):
    def test_schemas_crescem_sem_mudar_nome_da_ferramenta(self):
        for braco, n in [('minimo', 1), ('intermediario', 3), ('completo', 5)]:
            tool = convert_to_openai_tool(BRAÇOS[braco], strict=True)['function']
            with self.subTest(braco=braco):
                self.assertEqual(tool['name'], 'DecisaoMinima')
                parametros = tool['parameters']
                self.assertEqual(len(parametros['properties']), n)
                self.assertEqual(set(parametros['required']), set(parametros['properties']))
                self.assertEqual(parametros['properties']['informacao_suficiente'], {'type': 'boolean'})
                self.assertFalse(parametros['additionalProperties'])

    def test_prompts_reusam_regras_e_entrada(self):
        a, b, c = [prompt(braco, 'Exemplo').rsplit('\n\n', 2) for braco in BRAÇOS]
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[0], c[0])
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[2], c[2])
        self.assertTrue(b[1].startswith(a[1] + '\n'))
        self.assertTrue(c[1].startswith(b[1] + '\n'))

    def test_intermediario_valida_coerencia_sem_exigir_mensagem(self):
        schema = BRAÇOS['intermediario']
        schema(informacao_suficiente=False, dados_faltantes=['regiao'], descricao_outro=None)
        for dados, descricao in [([], None), (['regiao', 'regiao'], None),
                                  (['outro'], None), (['regiao'], 'indevida')]:
            with self.subTest(dados=dados), self.assertRaises(ValidationError):
                schema(informacao_suficiente=False, dados_faltantes=dados, descricao_outro=descricao)

    def test_continuidade_preenchida_sem_pendencia_fica_invalida(self):
        modelo = Mock()
        raw = SimpleNamespace(tool_calls=[{'args': {'informacao_suficiente': True}}],
                              usage_metadata={'input_tokens': 10}, response_metadata={})
        invoke = modelo.with_structured_output.return_value.invoke
        invoke.return_value = {
            'raw': raw, 'parsing_error': None, 'parsed': BRAÇOS['completo'](
                informacao_suficiente=True, dados_faltantes=[], descricao_outro=None,
                mensagem_esclarecimento=None, continua_assunto_anterior=False),
        }
        linha = classificar('completo', modelo, 'Exemplo')
        self.assertEqual(linha['resultado'], 'invalida')
        self.assertIsNone(linha['decisao'])
        self.assertIs(linha['decisao_diagnostica'], True)
        invoke.assert_called_once()

    def test_planejamento_e_agregacao_preservam_pares_e_denominadores(self):
        itens = list(plano())
        self.assertEqual(len(itens), 600)
        ordens = Counter(tuple(l['braco'] for l in itens[i:i+3]) for i in range(0, 600, 3))
        self.assertEqual(set(ordens.values()), {33, 34})
        linhas = [l | {'resultado': 'valida', 'decisao': l['esperada'], 'chamadas': 1,
                      'fingerprint': 'sintetico'} for l in itens]
        linhas[1].update(resultado='invalida', decisao=None)
        m = resumir(linhas)
        v = m['contrastes']['minimo_vs_intermediario']
        self.assertEqual(v['pares'], {'so_primeiro': 1, 'ambos': 199})
        self.assertEqual(v['pares'], v['pares_mesmo_fingerprint'])
        self.assertEqual(m['braços']['minimo']['qualidade_adicional'], {})
        with self.assertRaisesRegex(ValueError, 'Relatório incompleto'):
            resumir(linhas[:-1])
