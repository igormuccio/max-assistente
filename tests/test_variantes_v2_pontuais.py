import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

import processamento
from variantes_v2_pontuais import REGRA_ORIGINAL, REGRA_PROPOSTA, carregar


def campos(dado=None, mensagem=None):
    return dict(informacao_suficiente=dado is None, dados_faltantes=[dado] if dado else [],
                descricao_outro=None, mensagem_esclarecimento=mensagem)


def llm_simulado(*saidas):
    llm = Mock()

    def estruturar(schema, *, method, strict):
        assert (method, strict) == ('function_calling', True)
        return Mock(invoke=lambda prompt: schema.model_validate(next(respostas)))

    respostas = iter(saidas)
    llm.with_structured_output.side_effect = estruturar
    return llm


class TestVariantesV2Pontuais(unittest.TestCase):
    def test_schema_e_prompt_isolados(self):
        baseline, postagem, prazo = map(carregar, ('v2', 'postagem', 'prazo'))
        for pendencia in ((), ('Qual o prazo do meu pedido?',)):
            capturas = []
            for modulo in (baseline, postagem, prazo):
                llm = Mock()
                chamada = llm.with_structured_output.return_value.invoke
                schema = modulo._VerificacaoComPendencia if pendencia else modulo._VerificacaoSemPendencia
                campos_validos = campos()
                if pendencia:
                    campos_validos['continua_assunto_anterior'] = True
                chamada.return_value = schema.model_validate(campos_validos)
                resultado = modulo.verificar_informacao_suficiente(llm, 'Internacional.', pendencia)
                llm.with_structured_output.assert_called_once_with(schema, method='function_calling', strict=True)
                chamada.assert_called_once()
                self.assertIsInstance(resultado, modulo.VerificacaoInformacao)
                self.assertIs(resultado.continua_assunto_anterior, True if pendencia else None)
                capturas.append((convert_to_openai_tool(schema, strict=True), chamada.call_args.args[0]))
            (schema_v2, prompt_v2), (schema_postagem, prompt_postagem), (schema_prazo, prompt_prazo) = capturas
            self.assertEqual(schema_v2, schema_prazo)
            self.assertEqual(prompt_v2, prompt_postagem)
            self.assertEqual(prompt_prazo, prompt_v2.replace(REGRA_ORIGINAL, REGRA_PROPOSTA, 1))
            self.assertNotEqual(schema_v2, schema_postagem)
            enum_postagem = schema_postagem['function']['parameters']['properties']['dados_faltantes']['items']['enum']
            enum_postagem[enum_postagem.index('confirmacao_postagem')] = 'tempo_desde_pedido'
            self.assertEqual(schema_v2, schema_postagem)

    def test_categoria_validada_sem_conversao(self):
        postagem = carregar('postagem')
        for pendencia in ((), ('Meu pedido está atrasado?',)):
            for dado in ('confirmacao_postagem', 'tempo_desde_pedido'):
                dados = campos(dado, 'Quando a postagem foi confirmada?')
                if pendencia:
                    dados['continua_assunto_anterior'] = True
                llm = llm_simulado(dados)
                if dado == 'tempo_desde_pedido':
                    with self.assertRaises(ValidationError):
                        postagem.verificar_informacao_suficiente(llm, 'Foi postado.', pendencia)
                else:
                    resultado = postagem.verificar_informacao_suficiente(llm, 'Foi postado.', pendencia)
                    self.assertEqual(resultado.model_dump(mode='json')['dados_faltantes'], [dado])
            for invalido in (campos('confirmacao_postagem'), campos('outro', 'Quando?')):
                if pendencia:
                    invalido['continua_assunto_anterior'] = True
                with self.assertRaises(ValidationError):
                    postagem.verificar_informacao_suficiente(llm_simulado(invalido), 'Foi postado.', pendencia)
            if pendencia:
                with self.assertRaises(ValidationError):
                    postagem.verificar_informacao_suficiente(
                        llm_simulado(dict(campos(), continua_assunto_anterior='true')), 'Foi postado.', pendencia)

    def test_fluxo_com_pendencia_e_busca_apos_complemento(self):
        exemplos = (
            ('v2', 'Meu pedido para o Sul já venceu?', (), 'tempo_desde_pedido',
             'Quando a postagem foi confirmada?', 'Há sete dias úteis.'),
            ('postagem', 'Meu pedido para o Sul já venceu?', (), 'confirmacao_postagem',
             'Quando a postagem foi confirmada?', 'Há sete dias úteis.'),
            ('prazo', 'Internacional.', ('Qual é o prazo do meu pedido?',), 'pais_destino',
             'Qual é o país de destino?', 'Portugal.'),
            ('prazo', 'Qual é o prazo do meu pedido internacional?', (), 'pais_destino',
             'Qual é o país de destino?', 'Portugal.'),
        )
        for variante, pergunta, pendencia, dado, mensagem, complemento in exemplos:
            with self.subTest(variante=variante, pendencia=pendencia):
                saida = campos(dado, mensagem)
                if pendencia:
                    saida['continua_assunto_anterior'] = True
                llm = llm_simulado(saida, dict(campos(), continua_assunto_anterior=True))
                estado = dict(llm_verificador=llm, esclarecimento_pendente=pendencia,
                              messages=[], retriever=Mock(), tentativas_sem_contexto=0,
                              cliente=SimpleNamespace(id=7), conversa=SimpleNamespace(cliente_id=7))
                for papel in ('llm_chat', 'llm_chat_com_tools'):
                    estado[papel] = Mock()
                    estado[papel]._get_request_payload.return_value = {'messages': []}
                with (
                    patch.object(processamento, 'eh_intencao_saida', return_value=False),
                    patch.object(processamento, 'eh_saudacao', return_value=False),
                    patch.object(processamento, '_registrar_mensagens') as gravar,
                    patch.object(processamento, 'buscar_contexto', return_value='') as buscar,
                    patch.object(processamento, 'classificar_suficiencia',
                                 carregar(variante).verificar_informacao_suficiente),
                ):
                    estado.update(vectorstore_saida=None, vectorstore_saudacoes=None)
                    resultado = processamento.processar_pergunta(pergunta, estado)
                    self.assertEqual(resultado['mensagem_esclarecimento'], mensagem)
                    self.assertEqual(estado['esclarecimento_pendente'], (*pendencia, pergunta))
                    gravar.assert_called_once_with(estado, ('cliente', pergunta), ('max', mensagem))
                    buscar.assert_not_called()
                    processamento.processar_pergunta(complemento, estado)
                    buscar.assert_called_once_with(estado['retriever'], '\n'.join((*pendencia, pergunta, complemento)))
                    self.assertNotIn('esclarecimento_pendente', estado)
                    self.assertEqual(llm.with_structured_output.call_count, 2)
