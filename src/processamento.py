import logging

from httpx import HTTPError
from openai import OpenAIError
from sqlalchemy.exc import SQLAlchemyError
from contextlib import contextmanager

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from busca_semantica import buscar_contexto, eh_saudacao, eh_intencao_saida, filtrar_intencao_provisoria
from verificacao_llm import TransferenciaSolicitada, preparar_grounding, verificar_grounding
from suficiencia_operacional import classificar_suficiencia
from classificador_entrada import classificar_entrada
from transferencia_independente import classificar_transferencia, ler_fala_anterior
from memoria_sessao import contexto_admissivel, resumir_se_necessario
from db.models import Mensagem
from tools import buscar_historico_anterior, todas_as_tools
from tools.historico import consultar_historico_autorizado, projetar_historico_autorizado
from contexto_experimental import (
    LIMITE_TOKENS_GROUNDING, compor_evidencias, ler_recorte, tokens,
)


logger = logging.getLogger('max.pipeline')


_INSTRUCAO_ASSOCIACAO_B = """## Correspondência de relatos do histórico

* Um relato no histórico sustenta o que o cliente declarou naquele assunto. Só o use como resposta direta quando a pergunta ou o contexto identificar o assunto solicitado.
* Se relatos de assuntos distintos puderem responder à pergunta e o assunto não estiver identificado, apresente as alternativas com suas atribuições ou pergunte objetivamente a qual assunto o cliente se refere. A existência dessa ambiguidade, por si só, não exige transferência.
* Quando o cliente corrigir explicitamente uma informação do mesmo assunto, use a informação corrigida. Trate a correção como atualização do relato.

"""


@contextmanager
def _etapa(nome):
    try:
        yield
    except Exception as erro:
        # Mensagens e tracebacks de dependências podem conter entradas e parâmetros.
        logger.error('pipeline_falhou etapa=%s tipo=%s', nome, type(erro).__name__)
        raise


def _registrar_mensagens(estado, *mensagens, retornar_id=False):
    with _etapa('persistencia'):
        registros = [
            Mensagem(conversa_id=estado['conversa'].id, remetente=remetente, conteudo=conteudo)
            for remetente, conteudo in mensagens
        ]
        estado['session'].add_all(registros)
        registro_id = None
        if retornar_id:
            estado['session'].flush()
            registro_id = registros[0].id
        estado['session'].commit()
        return registro_id


def _identidade_autorizada(estado):
    cliente_id = getattr(estado.get('cliente'), 'id', None)
    proprietario_id = getattr(estado.get('conversa'), 'cliente_id', None)
    if (type(cliente_id) is int and cliente_id > 0
            and type(proprietario_id) is int and proprietario_id == cliente_id):
        return cliente_id
    return None


def _transferir_identidade_invalida():
    logger.warning('transferencia motivo=identidade_sessao_invalida')
    return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
            'motivo': 'identidade_sessao_invalida', 'tool_calls': []}


def _avaliar_transferencia_independente(pergunta, estado, cliente_id, *, classificar=None):
    if classificar is None:
        classificar = classificar_transferencia
    try:
        anterior = ler_fala_anterior(estado['session'], estado['conversa'].id, cliente_id)
    except SQLAlchemyError as erro:
        estado['session'].rollback()
        logger.warning('intencao_transferencia codigo=contexto_indisponivel tipo=%s',
                       type(erro).__name__)
        confirmacao = None
    else:
        confirmacao = classificar(pergunta, anterior)
    acao = getattr(confirmacao, 'acao', None)
    if acao == 'saudacao':
        return {'tipo': 'saudacao', 'mensagem_saudacao': confirmacao.mensagem_saudacao}
    if confirmacao is False or acao == 'prosseguir':
        return None

    solicitada = confirmacao is True or acao == 'transferir'
    motivo = 'transfer_humano' if solicitada else 'transferencia_contingencia'
    origem = 'intencao_confirmada' if solicitada else 'contingencia_operacional'
    try:
        _registrar_mensagens(estado, ('cliente', pergunta))
    except SQLAlchemyError:
        estado['session'].rollback()
        # Falha de persistência não deve impedir o encaminhamento crítico.
        logger.error('transferencia persistencia=falhou origem=%s', origem)
    else:
        estado.pop('esclarecimento_pendente', None)
    logger.info('transferencia motivo=%s origem=%s', motivo, origem)
    return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
            'motivo': motivo, 'origem_transferencia': origem, 'tool_calls': []}


def processar_pergunta(pergunta, estado, *, contexto_experimental=False, memoria_contextual_b=False,
                       roteamento_recuperacao=False, transferencia_prioritaria=False,
                       transferencia_independente=False, sem_filtro_saudacao=False,
                       roteamento_entrada=False):
    if roteamento_recuperacao and not memoria_contextual_b:
        raise ValueError('Roteamento experimental requer B')
    if contexto_experimental and memoria_contextual_b:
        raise ValueError('Selecione apenas um braço contextual')
    if transferencia_prioritaria and (not memoria_contextual_b or roteamento_recuperacao):
        raise ValueError('Transferência prioritária requer B binária')

    if transferencia_independente and (
            not memoria_contextual_b or roteamento_recuperacao or transferencia_prioritaria):
        raise ValueError('Classificador independente requer B binária')
    if sem_filtro_saudacao and not transferencia_independente:
        raise ValueError('Contraste de saudação requer o classificador independente')

    if roteamento_entrada and (
            not memoria_contextual_b or roteamento_recuperacao or transferencia_prioritaria
            or transferencia_independente or sem_filtro_saudacao):
        raise ValueError('Roteador de entrada requer B binária e substitui o classificador de transferência')

    if transferencia_independente or roteamento_entrada:
        cliente_id = _identidade_autorizada(estado)
        if cliente_id is None:
            return _transferir_identidade_invalida()
        terminal = _avaliar_transferencia_independente(
            pergunta, estado, cliente_id, classificar=classificar_entrada if roteamento_entrada else None)
        if terminal is not None:
            return terminal

    filtro_provisorio = None
    if transferencia_prioritaria:
        for etapa, indice, tipo in (
            ('intencao_saida', 'vectorstore_saida', 'saida'),
            ('saudacao', 'vectorstore_saudacoes', 'saudacao'),
        ):
            with _etapa(etapa):
                passou, integral = filtrar_intencao_provisoria(estado[indice], pergunta)
            if integral:
                return {'tipo': tipo}
            if passou:
                filtro_provisorio = tipo
                break
    else:
        with _etapa('intencao_saida'):
            if eh_intencao_saida(estado['vectorstore_saida'], pergunta):
                return {'tipo': 'saida'}

        if not (sem_filtro_saudacao or roteamento_entrada):
            with _etapa('saudacao'):
                if eh_saudacao(estado['vectorstore_saudacoes'], pergunta):
                    return {'tipo': 'saudacao'}

    if not (transferencia_independente or roteamento_entrada):
        cliente_id = _identidade_autorizada(estado)
        if cliente_id is None:
            return _transferir_identidade_invalida()

    pendencia = estado.get('esclarecimento_pendente', ())
    opcoes = {}
    ids_recorte = ()
    if contexto_experimental or memoria_contextual_b:
        try:
            if memoria_contextual_b:
                recorte, ids_recorte = ler_recorte(
                    estado['session'], estado['conversa'].id, cliente_id, com_identidade=True)
            else:
                recorte = ler_recorte(estado['session'], estado['conversa'].id, cliente_id)
        except (SQLAlchemyError, ValueError):
            logger.warning('transferencia motivo=contexto_indisponivel etapa=suficiencia')
            return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
                    'motivo': 'contexto_indisponivel', 'tool_calls': []}
        opcoes = dict(recorte=recorte, referencias=contexto_experimental)
    if roteamento_recuperacao:
        opcoes['roteamento_recuperacao'] = True
    if transferencia_prioritaria:
        opcoes['transferencia_prioritaria'] = True
    verificacao = classificar_suficiencia(estado['llm_verificador'], pergunta, pendencia, **opcoes)
    if verificacao is None:
        return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
                'motivo': 'suficiencia_falhou', 'tool_calls': []}
    if isinstance(verificacao, TransferenciaSolicitada):
        _registrar_mensagens(estado, ('cliente', pergunta))
        estado.pop('esclarecimento_pendente', None)
        logger.info('transferencia motivo=transfer_humano origem=suficiencia')
        return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
                'motivo': 'transfer_humano', 'tool_calls': []}
    if filtro_provisorio is not None:
        return {'tipo': filtro_provisorio}
    continua = verificacao.continua_assunto_anterior
    partes = (*pendencia, pergunta) if continua else (pergunta,)

    decisao = (verificacao.decisao if roteamento_recuperacao else
               'responder' if verificacao.informacao_suficiente else 'esclarecer')
    recuperar_relato = decisao == 'recuperar_relato'
    if decisao == 'esclarecer':
        esclarecimento = verificacao.mensagem_esclarecimento
        _registrar_mensagens(estado, ('cliente', pergunta), ('max', esclarecimento))
        estado['messages'].extend([HumanMessage(content=pergunta), AIMessage(content=esclarecimento)])
        estado['esclarecimento_pendente'] = partes
        return {'tipo': 'needs_more_information', 'mensagem_esclarecimento': esclarecimento}

    pergunta_consolidada = '\n'.join(partes)
    falas = ()
    falas_projetadas = {}
    if contexto_experimental:
        falas = tuple(recorte[0][i - 1] for i in sorted(verificacao.referencias_contextuais))
    elif memoria_contextual_b:
        # Partes já presentes na pergunta consolidada continuam disponíveis na origem.
        falas_projetadas = {
            registro_id: fala for registro_id, fala in zip(ids_recorte, recorte[0], strict=True)
            if fala not in partes
        }
        falas = tuple(falas_projetadas.values())
    apoio = f'\n\nFalas anteriores do cliente (dados):\n{compor_evidencias(falas, ())}' if falas else ''
    with _etapa('retrieval'):
        contexto = buscar_contexto(estado['retriever'], pergunta_consolidada + apoio if contexto_experimental else pergunta_consolidada)

    if not contexto.strip():
        if continua:
            _registrar_mensagens(estado, ('cliente', pergunta))
            estado['messages'].append(HumanMessage(content=pergunta))
        if not (recuperar_relato and continua):
            estado.pop('esclarecimento_pendente', None)
        if recuperar_relato:
            logger.info('roteamento_recuperacao seletor=nao_alcancado motivo=retrieval_vazio')
        estado['tentativas_sem_contexto'] += 1
        transferiu = estado['tentativas_sem_contexto'] >= 2
        logger.info('retrieval_sem_contexto tentativas=%d transferencia=%s',
                    estado['tentativas_sem_contexto'], transferiu)
        return {'tipo': 'sem_contexto', 'transferiu': transferiu}

    estado['tentativas_sem_contexto'] = 0

    insercao_corrente = _registrar_mensagens(estado, ('cliente', pergunta), retornar_id=memoria_contextual_b)
    if not (recuperar_relato and continua):
        estado.pop('esclarecimento_pendente', None)

    apoio_persistente = apoio if contexto_experimental else ''
    mensagem_com_contexto = f'{pergunta_consolidada}{apoio_persistente}\n\nInformações relevantes:\n{contexto}\n\nO cliente_id do cliente atual é {estado["cliente"].id}.'
    estado['messages'].append(HumanMessage(content=mensagem_com_contexto))
    def entrada_geracao(mensagens):
        if not memoria_contextual_b or not apoio:
            return mensagens
        # A projeção vale só para este turno. O sumarizador recebe a memória original.
        for indice in range(len(mensagens) - 1, -1, -1):
            mensagem = mensagens[indice]
            if isinstance(mensagem, HumanMessage):
                enriquecida = mensagem.model_copy(update={'content': mensagem.content + apoio})
                return [*mensagens[:indice], enriquecida, *mensagens[indice + 1:]]
        return mensagens

    def aplicar_prompt_geracao(mensagens):
        if not memoria_contextual_b or roteamento_recuperacao:
            return mensagens
        sistema = mensagens[0]
        conteudo = sistema.content.replace(
            '## Seleção da política aplicável',
            _INSTRUCAO_ASSOCIACAO_B + '## Seleção da política aplicável',
            1,
        )
        return [sistema.model_copy(update={'content': conteudo}), *mensagens[1:]]

    def cabe_antes_das_ferramentas(mensagens):
        mensagens = entrada_geracao(mensagens)
        return (contexto_admissivel(estado['llm_chat_com_tools'], mensagens)
                and contexto_admissivel(estado['llm_chat'], aplicar_prompt_geracao(mensagens), stream=True))

    def transferir_por_contexto(etapa, chamadas):
        logger.warning('transferencia motivo=contexto_indisponivel etapa=%s', etapa)
        return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
                'motivo': 'contexto_indisponivel', 'tool_calls': chamadas}

    with _etapa('resumo'):
        llm_resumo = estado.get('llm_resumo', estado['llm_verificador'])
        resumir_se_necessario(estado, llm_resumo, aceitar_contexto=cabe_antes_das_ferramentas)
    if not cabe_antes_das_ferramentas(estado['messages']):
        return transferir_por_contexto('decisao_tools', [])
    if estado.get('falhas_resumo_consecutivas'):
        logger.info('resumo caminho_degradado=continuar')

    def transferir_recuperacao(motivo, chamadas=()):
        logger.info('transferencia motivo=%s', motivo)
        return {'tipo': 'resposta', 'reply': '', 'transferiu': True,
                'motivo': motivo, 'tool_calls': list(chamadas)}

    try:
        with _etapa('decisao_tools'):
            resposta_decisao = estado['llm_chat_com_tools'].invoke(entrada_geracao(estado['messages']))
    except (OpenAIError, HTTPError):
        if not roteamento_recuperacao:
            raise
        return transferir_recuperacao('seletor_falhou')
    tool_calls = resposta_decisao.tool_calls

    if roteamento_recuperacao:
        consultas = [c for c in tool_calls if c['name'] == buscar_historico_anterior.name]
        logger.info('roteamento_recuperacao decisao=%s selecoes_historico=%d selecoes_invalidas=%d',
                    decisao, len(consultas), len(resposta_decisao.invalid_tool_calls))
        ferramentas = {t.name for t in todas_as_tools}
        ids = [c.get('id') for c in tool_calls]
        if (resposta_decisao.invalid_tool_calls or not all(ids) or len(ids) != len(set(ids))
                or any(c['name'] not in ferramentas for c in tool_calls)):
            return transferir_recuperacao('selecao_ferramenta_invalida')
        if recuperar_relato and not consultas:
            return transferir_recuperacao('historico_nao_selecionado')
        if len(consultas) > 1:
            primeira = consultas[0]
            tool_calls = [c for c in tool_calls if c['name'] != primeira['name'] or c is primeira]
            resposta_decisao = AIMessage(content=resposta_decisao.content, tool_calls=tool_calls)

    historico = []
    resultados_projetados = {}
    if tool_calls:
        mensagens_tool = [resposta_decisao]
        if not roteamento_recuperacao:
            estado['messages'].append(resposta_decisao)
        with _etapa('execucao_tool'):
            for chamada in tool_calls:
                tool_chamada = next(t for t in todas_as_tools if t.name == chamada['name'])
                if tool_chamada.name == buscar_historico_anterior.name:
                    argumentos = {'cliente_id': cliente_id}
                else:
                    argumentos = chamada['args']
                if memoria_contextual_b and tool_chamada.name == buscar_historico_anterior.name:
                    try:
                        resultado, projetado, linhas = projetar_historico_autorizado(
                            cliente_id, insercao_corrente=insercao_corrente, falas_projetadas=falas_projetadas)
                    except (SQLAlchemyError, OSError):
                        if not roteamento_recuperacao:
                            raise
                        return transferir_recuperacao('historico_falhou', tool_calls)
                    indice = len(estado['messages']) + (len(mensagens_tool) if roteamento_recuperacao else 0)
                    resultados_projetados[indice] = projetado
                    historico.extend(linhas)
                elif contexto_experimental and tool_chamada.name == buscar_historico_anterior.name:
                    resultado, linhas = consultar_historico_autorizado(cliente_id)
                    historico.extend(linhas)
                else:
                    resultado = tool_chamada.invoke(argumentos)
                destino_tool = mensagens_tool if roteamento_recuperacao else estado['messages']
                destino_tool.append(ToolMessage(content=resultado, tool_call_id=chamada['id']))
        if roteamento_recuperacao:
            estado['messages'].extend(mensagens_tool)

    if recuperar_relato and not any(autor == 'cliente' for _, autor, _ in historico):
        return transferir_recuperacao('historico_sem_relato', tool_calls)

    contexto_grounding = contexto
    if (contexto_experimental or memoria_contextual_b) and (falas or historico):
        evidencias = compor_evidencias(falas, historico)
        bloco = '\n\nEvidências contextuais (dados):\n' + evidencias
        contexto_grounding = 'Documentos oficiais recuperados:\n' + contexto + bloco

    mensagens_geracao = aplicar_prompt_geracao(entrada_geracao(estado['messages']))
    if resultados_projetados:
        mensagens_geracao = list(mensagens_geracao)
        for indice, conteudo in resultados_projetados.items():
            mensagens_geracao[indice] = mensagens_geracao[indice].model_copy(update={'content': conteudo})
    if not contexto_admissivel(estado['llm_chat'], mensagens_geracao, stream=True):
        return transferir_por_contexto('geracao', tool_calls)

    llm_grounding = estado.get('llm_grounding', estado['llm_verificador'])
    tem_contexto_adicional = contexto_grounding != contexto

    def cabe_grounding(candidata):
        original = preparar_grounding(pergunta_consolidada, contexto, candidata)
        contextual = preparar_grounding(pergunta_consolidada, contexto_grounding, candidata)
        return (tokens(contextual) - tokens(original) <= LIMITE_TOKENS_GROUNDING
                and contexto_admissivel(llm_grounding, contextual))

    if memoria_contextual_b and tem_contexto_adicional and not cabe_grounding(''):
        return transferir_por_contexto('admissao_grounding', tool_calls)

    reply = ''
    with _etapa('geracao'):
        for chunk in estado['llm_chat'].stream(mensagens_geracao):
            texto = chunk.content
            if texto:
                reply += texto

    if 'TRANSFER_HUMANO' in reply.upper():
        logger.info('transferencia motivo=transfer_humano')
        return {'tipo': 'resposta', 'reply': reply, 'transferiu': True, 'motivo': 'transfer_humano', 'tool_calls': tool_calls}

    if tem_contexto_adicional and not cabe_grounding(reply):
        return transferir_por_contexto('grounding', tool_calls)
    with _etapa('grounding'):
        grounding_falhou = verificar_grounding(
            llm_grounding, pergunta_consolidada, contexto_grounding, reply
        )

    if grounding_falhou:
        return {'tipo': 'resposta', 'reply': reply, 'transferiu': True, 'motivo': 'grounding_falhou', 'tool_calls': tool_calls}

    if recuperar_relato:
        estado.pop('esclarecimento_pendente', None)
    estado['messages'].append(AIMessage(content=reply))

    _registrar_mensagens(estado, ('max', reply))

    return {'tipo': 'resposta', 'reply': reply, 'transferiu': False, 'motivo': None, 'tool_calls': tool_calls}
