import json
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from threading import Barrier, Lock
from time import sleep

import httpx

# Bloqueia leitura por este processo, inclusive se algum import passar a chamar o loader legado.
def impedir_holdout(evento, args):
    if evento == 'open' and isinstance(args[0], (str, bytes)) and 'holdout_suficiencia' in str(args[0]):
        raise AssertionError('O ensaio V4 tentou abrir o holdout')


sys.addaudithook(impedir_holdout)

from executar_experimento_v4 import executar, ler_linhas, relatorio, plano, _pontuacao, _projetar
from verificador_experimental_v4 import PROMPT


def mock_resposta(payload, *, ambiguo=False, truncada=False, entrada=800):
    ferramenta = payload['tools'][0]['function']
    campos = dict(informacao_suficiente=not ambiguo, dados_faltantes=['tipo_destino'] if ambiguo else [],
                  descricao_outro=None, mensagem_esclarecimento='Pode esclarecer a rota? token: oculto'
                  if ambiguo else None)
    if 'continua_assunto_anterior' in ferramenta['parameters']['required']:
        campos['continua_assunto_anterior'] = True
    return httpx.Response(200, json={'model': 'gpt-6-luna', 'choices': [{
        'index': 0, 'finish_reason': 'length' if truncada else 'tool_calls',
        'message': {'role': 'assistant', 'tool_calls': [{
            'id': 'mock', 'type': 'function',
            'function': {'name': ferramenta['name'], 'arguments': json.dumps(campos)},
        }]}}],
        'usage': {'prompt_tokens': entrada, 'completion_tokens': 100, 'total_tokens': entrada + 100,
                  'prompt_tokens_details': {'cached_tokens': 20},
                  'completion_tokens_details': {'reasoning_tokens': 0}},
    })


class TestColetaV4(unittest.TestCase):
    def test_prompt_literal(self):
        doc = Path('docs/arquivo/experimentos-assistidos-codex.md').read_text().split('### 6.7 V4-proposta —', 1)[1]
        aprovado = doc.split('```text\n', 1)[1].split('\n```', 1)[0]
        self.assertEqual(PROMPT.read_text().removesuffix('\n'), aprovado)
        self.assertEqual(len(aprovado), 2749)

    def coletar(self, path, mock, **opcoes):
        return executar(path, 'mock', transporte=httpx.MockTransport(mock),
                       base_url='https://mock.local/v1', **opcoes)

    def test_600_envios_e_adjudicacao(self):
        trava = Lock()
        barreira = Barrier(4)
        ativos = pico = chamadas = 0
        templates = Counter()
        texto_v4 = PROMPT.read_text().removesuffix('\n')

        def simular(req):
            nonlocal ativos, pico, chamadas
            with trava:
                chamados = chamadas = chamadas + 1
                ativos += 1
                pico = max(pico, ativos)
            if chamados <= 4:
                barreira.wait(timeout=5)
            payload = json.loads(req.content)
            self.assertEqual(payload['temperature'], 0)
            funcao = payload['tools'][0]['function']
            campos = funcao['parameters']['properties']
            campo_enum = campos['dados_faltantes']['items']['enum']
            pendencia = 'continua_assunto_anterior' in campos
            braco = 'v4' if 'confirmacao_postagem' in campo_enum else 'v2'
            prompt_enviado = payload['messages'][0]['content']
            if braco == 'v4':
                _, _, entrada = prompt_enviado.rpartition('\nEntrada: ')
                self.assertEqual(pendencia, bool(json.loads(entrada)['pendencia']))
                instrucao = ('Retorne continua_assunto_anterior como booleano. Use true se a mensagem continuar, '
                             'complementar ou corrigir o assunto e considere as falas anteriores, dando prioridade '
                             'à correção mais recente. Se for novo assunto, use false e avalie só a mensagem atual.'
                             if pendencia else 'Avalie somente a mensagem atual. Retorne apenas os quatro campos do schema de transporte.')
                self.assertEqual(prompt_enviado, texto_v4.format(instrucao_continuidade=instrucao, entrada=entrada))
            else:
                self.assertTrue(prompt_enviado.startswith('Classifique a suficiência da entrada'))
            with trava:
                templates[braco, pendencia] += 1
            self.assertEqual(payload['max_completion_tokens'], 1024)
            self.assertEqual(req.extensions['timeout']['read'], 45)
            sleep(.001)
            with trava:
                ativos -= 1
            return mock_resposta(payload, ambiguo=chamados == 1, truncada=chamados == 2)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'coleta'
            meta = self.coletar(path, simular)
            self.assertIsNone(meta['interrupcao'])
            self.assertEqual(meta['requisicoes'], {'regressao': 480, 'controles': 120})
            self.assertEqual((chamadas, pico), (600, 4))
            self.assertEqual(templates, {(b, p): 40 if p else 260
                                         for b in ('v2', 'v4') for p in (True, False)})
            self.assertEqual(meta['tokens_entrada_reportados'], 480000)
            linhas = ler_linhas(path / 'registros.jsonl')
            self.assertEqual(Counter((r['bloco'], r['braco']) for r in linhas), {
                ('regressao', 'v2'): 240, ('regressao', 'v4'): 240,
                ('controles', 'v2'): 60, ('controles', 'v4'): 60})
            pares = defaultdict(list)
            for r in linhas:
                pares[r['bloco'], r['repeticao'], r['caso'], r['turno']].append(r['braco'])
            self.assertEqual(len(pares), 300)
            ordens = defaultdict(Counter)
            for (bloco, _, caso, turno), ordem in pares.items():
                self.assertEqual(set(ordem), {'v2', 'v4'})
                self.assertEqual(len(ordem), 2)
                ordens[bloco, caso, turno][tuple(ordem)] += 1
            self.assertTrue(all(sorted(c.values()) == [5, 5] for c in ordens.values()))
            ficha, = json.loads((path / 'fichas_cegas.json').read_text())
            self.assertEqual(set(ficha), {'id', 'pergunta', 'pendencia', 'mensagem'})
            self.assertIn('[omitido]', ficha['mensagem'])
            self.assertNotIn('oculto', (path / 'fichas_cegas.json').read_text())
            self.assertNotIn('esclarecer a rota', (path / 'registros.jsonl').read_text())
            with self.assertRaisesRegex(ValueError, 'Pareceres'):
                relatorio(path)
            fatos = dict(imediatos=['tipo_destino'], condicionais={}, rota_explicita=False,
                         contexto_internacional=False, indecifravel=False)
            contrario = dict(fatos, rota_explicita=True)
            with self.assertRaisesRegex(ValueError, 'consenso'):
                relatorio(path, {ficha['id']: [fatos, contrario]})
            resumo = relatorio(path, {ficha['id']: [fatos, contrario, fatos]})
            for braco in ('v2', 'v4'):
                self.assertEqual(resumo['controles'][braco]['liberacao_indevida']['n'], 20)
                self.assertFalse(resumo['controles'][braco]['criterios']['liberacao_indevida'])
                self.assertAlmostEqual(resumo['regressao'][braco]['custo_estimado_usd'], 240 * .0001282)
            self.assertEqual(sum(r['resultado'] == 'estrutural' for r in linhas), 1)
            self.assertTrue(any(r.get('diagnostico', {}).get('codigo') == 'truncamento_limite_saida' for r in linhas))
            self.assertNotEqual(resumo['implementacao_mesmo_gabarito_v3'], {})
            self.assertEqual(resumo['referencia_secundaria_historica_v3']['regressao']['contrato']['n'], 219)
            (path / 'fichas_cegas.json').write_text('[]')
            with self.assertRaisesRegex(ValueError, 'divergiram'):
                relatorio(path)

    def test_equivalencia_legada_e_projecao_preservam_rotulos(self):
        caso = next(p for p in plano()['regressao'][0] if p[1][0] == 'outro-postagem-positiva')
        turno = caso[2][0]
        saida = dict(informacao_suficiente=False, dados_faltantes=['outro'],
                     descricao_outro='Confirmação de postagem', mensagem_esclarecimento='Quando foi postado?',
                     continua_assunto_anterior=None)
        for braco in ('v2', 'v4'):
            r = dict(braco=braco, resultado='valida', saida=saida)
            _pontuacao(r, turno)
            self.assertIs(r['v3_comum']['contrato_correto'], braco == 'v2')
        self.assertEqual(_projetar({'dados_faltantes': ['tempo_desde_pedido']})['dados_faltantes'],
                         ['tempo_desde_pedido'])

    def test_parada_tecnica_sem_retry(self):
        barreira = Barrier(4)
        trava = Lock()
        chamadas = 0
        def simular(req):
            nonlocal chamadas
            with trava:
                numero = chamadas = chamadas + 1
            barreira.wait(timeout=5)
            if numero == 1:
                return httpx.Response(429, json={'error': {'message': 'privado'}})
            sleep(.05)
            return mock_resposta(json.loads(req.content))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'falha'
            meta = self.coletar(path, simular)
            self.assertEqual(chamadas, 4)
            self.assertEqual(meta['interrupcao'], 'falha_tecnica')
            self.assertEqual(len(ler_linhas(path / 'registros.jsonl')), 4)
            self.assertNotIn('privado', (path / 'registros.jsonl').read_text())

    def test_reserva_observacional(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'reserva'
            meta = self.coletar(path, lambda req: mock_resposta(json.loads(req.content)),
                                reserva_entrada=1)
            self.assertEqual(meta['interrupcao'], 'reserva_entrada')
            self.assertIn(meta['requisicoes']['regressao'], range(1, 5))
            self.assertNotIn('controles', meta['requisicoes'])
