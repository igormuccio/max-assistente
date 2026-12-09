"""Avaliação dirigida. Sem --api, apenas lista o plano e valida o gabarito."""
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def carregar_casos():
    return json.loads(Path(__file__).with_name('casos_suficiencia.json').read_text(encoding='utf-8'))


def _rodar_repeticao(numero, casos, verificar, gravar, medicao=None):
    from httpx import HTTPError
    from langchain_core.exceptions import OutputParserException
    from openai import APIError
    from pydantic import ValidationError

    for caso in casos:
        pendencia = ()
        falha_anterior = None
        for indice, (pergunta, continuidade, dados) in enumerate(caso['turnos'], 1):
            linha = {
                'repeticao': numero, 'caso': caso['id'], 'turno': indice,
                'comprometido_por': falha_anterior, 'pendencia': list(pendencia),
                'esperado': {'dados_faltantes': dados, 'continua_assunto_anterior': continuidade},
                'requisicoes': [],
            }
            if medicao is not None:
                medicao[:] = [linha]
            if falha_anterior and falha_anterior['tipo'] != 'semantica':
                linha['resultado'] = 'nao_executado_dependente'
                gravar(linha)
                continue
            try:
                resposta = verificar(pergunta, pendencia)
            except (APIError, HTTPError) as erro:
                linha.update(resultado='api', erro=type(erro).__name__)
            except (ValidationError, OutputParserException, ValueError) as erro:
                linha.update(resultado='estrutural', erro=type(erro).__name__)
                if isinstance(erro, ValidationError):
                    linha['validacao'] = [
                        {'tipo': detalhe['type'], 'campo': list(detalhe['loc'])}
                        for detalhe in erro.errors(include_input=False, include_context=False)
                    ]
            else:
                ambigua = caso.get('ambiguo') and indice > 1
                categorias = {dado.value for dado in resposta.dados_faltantes}
                divergencias = []
                if resposta.informacao_suficiente != (not dados):
                    divergencias.append('suficiencia')
                if categorias != set(dados):
                    divergencias.append('categorias')
                if not ambigua and resposta.continua_assunto_anterior is not continuidade:
                    divergencias.append('continuidade')
                linha.update(
                    resultado='semantica' if divergencias else 'gabarito_ok',
                    divergencias=divergencias, saida=resposta.model_dump(mode='json'),
                )
                partes = (*pendencia, pergunta) if resposta.continua_assunto_anterior else (pergunta,)
                pendencia = () if resposta.informacao_suficiente else partes
            if linha['resultado'] != 'gabarito_ok':
                falha_anterior = {'turno': indice, 'tipo': linha['resultado']}
            gravar(linha)


def avaliar_isolado(casos, repeticoes, relatorio):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    import httpx
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    from verificacao_llm import verificar_informacao_suficiente

    load_dotenv()
    chave = os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY')
    if not chave:
        raise SystemExit('Credencial da OpenAI indisponível no ambiente.')

    lock = Lock()
    with relatorio.open('x', encoding='utf-8') as arquivo:
        def gravar(linha):
            with lock:
                arquivo.write(json.dumps(linha, ensure_ascii=False) + '\n')
                arquivo.flush()

        def executar(numero):
            atual = []

            def ao_enviar(request):
                atual[0]['requisicoes'].append({})

            def ao_receber(response):
                registro = atual[0]['requisicoes'][-1]
                registro['status'] = response.status_code
                if response.is_success:
                    response.read()
                    corpo = response.json()
                    registro['uso'] = corpo.get('usage')
                    registro['modelo'] = corpo.get('model')
                    registro['system_fingerprint'] = corpo.get('system_fingerprint')

            with httpx.Client(
                event_hooks={'request': [ao_enviar], 'response': [ao_receber]},
                timeout=45, follow_redirects=False,
            ) as cliente:
                modelo = ChatOpenAI(
                    model='gpt-4o-mini', temperature=0, max_retries=0,
                    api_key=chave, base_url='https://api.openai.com/v1', http_client=cliente,
                    http_socket_options=(),
                )
                _rodar_repeticao(
                    numero, casos,
                    lambda pergunta, pendencia: verificar_informacao_suficiente(modelo, pergunta, pendencia),
                    gravar, atual,
                )
            print(f'Repetição {numero} registrada', flush=True)

        with ThreadPoolExecutor(max_workers=min(4, repeticoes)) as executor:
            list(executor.map(executar, range(1, repeticoes + 1)))

    linhas = [json.loads(linha) for linha in relatorio.read_text(encoding='utf-8').splitlines()]
    falhas = sum(linha['resultado'] != 'gabarito_ok' for linha in linhas)
    print(f'{len(linhas)} turnos registrados em {relatorio}')
    return falhas


def avaliar_pipeline(casos):
    from sqlalchemy import select
    from sqlalchemy.orm import Session
    from test_persistencia import (
        ChatOpenAI, Mensagem, carregar_base_conhecimento, carregar_indice_saudacoes,
        carregar_indice_saida, carregar_prompt, criar_cliente_e_conversa, montar_estado,
        todas_as_tools,
    )
    from db.session import engine
    import processamento

    chat = ChatOpenAI(model='gpt-4o-mini', temperature=0.3, streaming=True, max_retries=0)
    componentes = {
        'system_prompt': carregar_prompt(),
        'retriever': carregar_base_conhecimento(),
        'vectorstore_saudacoes': carregar_indice_saudacoes(),
        'vectorstore_saida': carregar_indice_saida(),
        'llm_chat': chat,
        'llm_chat_com_tools': chat.bind_tools(todas_as_tools),
        'llm_verificador': ChatOpenAI(model='gpt-4o-mini', temperature=0, max_retries=0),
    }
    falhas = 0
    for caso in casos:
        with engine.connect() as conexao, conexao.begin() as transacao:
            try:
                with Session(conexao, join_transaction_mode='create_savepoint') as session:
                    cliente, conversa = criar_cliente_e_conversa(session)
                    estado = montar_estado(session, cliente, conversa, **componentes)
                    esperado_db = []
                    pendencia = ()
                    for indice, (pergunta, continua, dados) in enumerate(caso['turnos'], 1):
                        with patch.object(processamento, 'buscar_contexto',
                                          wraps=processamento.buscar_contexto) as busca, patch.object(
                            processamento, 'verificar_grounding',
                            wraps=processamento.verificar_grounding,
                        ) as grounding:
                            retorno = processamento.processar_pergunta(pergunta, estado)
                        partes = (*pendencia, pergunta) if continua else (pergunta,)
                        esperado_db.append(('cliente', pergunta))
                        if dados:
                            mensagem = retorno.get('mensagem_esclarecimento')
                            pendencia = partes
                            passou = (retorno['tipo'] == 'needs_more_information' and bool(mensagem)
                                      and not busca.called and not grounding.called)
                        else:
                            mensagem = retorno.get('reply')
                            pendencia = ()
                            consolidada = '\n'.join(partes)
                            passou = (
                                retorno['tipo'] == 'resposta' and retorno.get('transferiu') is False
                                and busca.call_count == 1 and busca.call_args.args[1] == consolidada
                                and grounding.call_count == 1
                                and grounding.call_args.args[1] == consolidada
                                and any(m.content.startswith(consolidada + '\n\nInformações relevantes:')
                                        for m in estado['messages'] if isinstance(m.content, str))
                            )
                        esperado_db.append(('max', mensagem))
                        linhas = session.execute(
                            select(Mensagem.remetente, Mensagem.conteudo)
                            .where(Mensagem.conversa_id == conversa.id).order_by(Mensagem.id)
                        ).all()
                        passou = (passou and linhas == esperado_db
                                  and estado.get('esclarecimento_pendente', ()) == pendencia)
                        falhas += not passou
                        print(caso['id'], indice, 'FLUXO OK' if passou else 'DIVERGIU',
                              retorno['tipo'], mensagem)
                    print('Revisão humana:', caso['revisao'])
            finally:
                transacao.rollback()
    return falhas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api', action='store_true', help='Executa chamadas reais. Requer autorização.')
    parser.add_argument('--pipeline', action='store_true', help='Seleciona apenas os roteiros integrados.')
    parser.add_argument('--repeticoes', type=int, default=1, choices=range(1, 11))
    parser.add_argument('--relatorio', type=Path, default=Path('logs/application/avaliacao_suficiencia.jsonl'))
    args = parser.parse_args()
    casos = carregar_casos()
    assert len({caso['id'] for caso in casos}) == len(casos)
    for caso in casos:
        assert caso['turnos'][0][1] is None and caso['revisao']
        for pergunta, continua, dados in caso['turnos']:
            assert pergunta and (continua is None or isinstance(continua, bool))
            assert set(dados) <= {'tipo_destino', 'regiao', 'pais_destino', 'tempo_desde_pedido', 'outro'}
    if args.pipeline:
        casos = [caso for caso in casos if caso.get('pipeline')]
    print(f'{len(casos)} roteiros, {sum(len(caso["turnos"]) for caso in casos)} turnos')
    if not args.api:
        for caso in casos:
            print(caso['id'], '-', caso['revisao'])
        return 0
    if args.pipeline:
        if args.repeticoes != 1:
            parser.error('--repeticoes só se aplica à avaliação isolada')
        falhas = avaliar_pipeline(casos)
    else:
        args.relatorio.parent.mkdir(parents=True, exist_ok=True)
        falhas = avaliar_isolado(casos, args.repeticoes, args.relatorio)
    print(f'{falhas} divergências automáticas. A pertinência semântica exige revisão humana.')
    return int(falhas > 0)


if __name__ == '__main__':
    raise SystemExit(main())
