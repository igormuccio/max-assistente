import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent


class TestIsolamentoLogging(unittest.TestCase):
    def test_aplicacao_e_sistema_gravam_em_arquivos_distintos(self):
        with tempfile.TemporaryDirectory() as temporario:
            programa = dedent("""
                import logging
                import sys
                import warnings
                from pathlib import Path
                from unittest.mock import Mock

                from configuracao_logging import configurar_logging
                from verificacao_llm import VerificacaoInformacao, verificar_informacao_suficiente

                diretorio = Path(sys.argv[1])
                configurar_logging(diretorio)
                configurar_logging(diretorio)
                app = logging.getLogger('max')
                assert not app.propagate
                assert len(app.handlers) == len(logging.getLogger().handlers) == 1
                dependencia = logging.getLogger('dependencia.sintetica')
                dependencia.setLevel(logging.INFO)
                dependencia.info('info_sintetico_dependencia')
                dependencia.warning('aviso_sintetico_dependencia')
                warnings.warn('aviso_sintetico_python')
                logging.getLogger('max.pipeline').error('falha_sintetica_pipeline')

                modelo = Mock()
                modelo.with_structured_output.return_value.invoke.return_value = (
                    VerificacaoInformacao.model_validate({
                        'informacao_suficiente': False,
                        'dados_faltantes': ['outro'],
                        'descricao_outro': 'Habilitação fitossanitária para remessa; nome: Ana-Sintetica; teste@example.invalid; 123456789',
                        'mensagem_esclarecimento': 'Qual é a unidade?',
                        'continua_assunto_anterior': None,
                    })
                )
                verificar_informacao_suficiente(modelo, 'mensagem_sintetica_privada')
            """)
            src = Path(__file__).resolve().parents[1] / 'src'
            subprocess.run(
                [sys.executable, '-c', f'import sys; sys.path.insert(0, {str(src)!r})\n' + programa,
                 temporario], check=True, capture_output=True, text=True,
            )
            pasta = Path(temporario)
            sistema = (pasta / 'app.log').read_text()
            app = (pasta / 'application' / 'app.log').read_text()
            self.assertIn('aviso_sintetico_dependencia', sistema)
            self.assertIn('aviso_sintetico_python', sistema)
            self.assertNotIn('aviso_sintetico', app)
            self.assertNotIn('info_sintetico_dependencia', app + sistema)
            self.assertNotIn('falha_sintetica_pipeline', sistema)
            self.assertNotIn('descricao_outro', sistema)
            self.assertEqual(app.count('falha_sintetica_pipeline'), 1)
            self.assertEqual(app.count("descricao_outro='Habilitação fitossanitária para remessa; [omitido]; [omitido]; [omitido]'"), 1)
            for dado in ['Ana-Sintetica', 'teste@example.invalid', '123456789',
                         'mensagem_sintetica_privada']:
                self.assertNotIn(dado, app + sistema)
