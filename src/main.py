from pathlib import Path

from configuracao_logging import configurar_logging

configurar_logging(Path(__file__).resolve().parents[1] / 'logs')

from inicializacao import carregar_prompt, carregar_base_conhecimento, carregar_indice_saudacoes, carregar_indice_saida
from db.models import Cliente, Conversa
from db.session import obter_session
from tools import todas_as_tools
from processamento import processar_pergunta
from configuracao_modelos import configurar_modelos
from memoria_sessao import LIMITE_SAIDA_RESUMO, TIMEOUT_RESUMO
from dotenv import load_dotenv
from httpx import Client
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage

load_dotenv()


def identificar_cliente(session):
    email = input('[Simulando login do site] Email do cliente: ').strip()

    cliente = session.query(Cliente).filter_by(email=email).first()

    if cliente:
        print(f'[Sistema]: Bem-vindo de volta, {cliente.nome}!')
    else:
        nome = input('[Sistema]: Cliente novo. Qual o seu nome? ').strip()
        cliente = Cliente(nome=nome, email=email)
        session.add(cliente)
        session.commit()
        print(f'[Sistema]: Cadastro criado, {cliente.nome}!')

    return cliente


def main(*, roteamento_entrada=False):
    print('Carregando Max...')
    system_prompt = carregar_prompt()
    retriever = carregar_base_conhecimento()
    vectorstore_saudacoes = {} if roteamento_entrada else {
        'vectorstore_saudacoes': carregar_indice_saudacoes()
    }
    vectorstore_saida = carregar_indice_saida()

    opcoes = configurar_modelos()
    llm_chat = ChatOpenAI(**opcoes['geracao'])
    llm_chat_com_tools = llm_chat.bind_tools(todas_as_tools)
    llm_grounding = ChatOpenAI(**opcoes['grounding'])

    with (
        Client(timeout=opcoes['suficiencia']['timeout'], follow_redirects=False) as http_suficiencia,
        Client(timeout=TIMEOUT_RESUMO, follow_redirects=False) as http_resumo,
        obter_session() as session,
    ):
        llm_suficiencia = ChatOpenAI(**opcoes['suficiencia'], http_client=http_suficiencia,
                                    http_socket_options=())
        llm_resumo = ChatOpenAI(**opcoes['resumo'], http_client=http_resumo, http_socket_options=(),
                               max_retries=0, timeout=TIMEOUT_RESUMO, max_completion_tokens=LIMITE_SAIDA_RESUMO)
        cliente = identificar_cliente(session)
        conversa = Conversa(cliente_id=cliente.id)
        session.add(conversa)
        session.commit()

        estado = {
            'session': session,
            'conversa': conversa,
            'cliente': cliente,
            'messages': [SystemMessage(content=system_prompt)],
            'tentativas_sem_contexto': 0,
            'retriever': retriever,
            **vectorstore_saudacoes,
            'vectorstore_saida': vectorstore_saida,
            'llm_chat': llm_chat,
            'llm_chat_com_tools': llm_chat_com_tools,
            'llm_verificador': llm_suficiencia,
            'llm_grounding': llm_grounding,
            'llm_resumo': llm_resumo,
        }

        print('Max: Olá! Sou o Max, assistente da XYZ Entregas. Como posso ajudar?')

        while True:
            pergunta = input('Você: ')
            if roteamento_entrada:
                resultado = processar_pergunta(
                    pergunta, estado, memoria_contextual_b=True, roteamento_entrada=True)
            else:
                resultado = processar_pergunta(pergunta, estado)

            if resultado['tipo'] == 'saida':
                print('Max: Até mais!')
                break

            if resultado['tipo'] == 'saudacao':
                print('Max:', resultado.get('mensagem_saudacao', 'Olá! Como posso te ajudar hoje?'))
                print()
                continue

            if resultado['tipo'] == 'needs_more_information':
                print(f"Max: {resultado['mensagem_esclarecimento']}")
                print()
                continue

            if resultado['tipo'] == 'sem_contexto':
                if resultado['transferiu']:
                    print('Max: Não consegui entender sua solicitação. Vou te transferir para um atendente.')
                    print('[Sistema]: Transferindo...')
                    break
                print('Max: Não entendi muito bem sua pergunta. Você pode explicar de outra forma, com mais detalhes sobre seu pedido?')
                print()
                continue

            if resultado['tipo'] == 'resposta':
                if resultado['motivo'] in ('transfer_humano', 'suficiencia_falhou', 'identidade_sessao_invalida',
                                           'contexto_indisponivel', 'transferencia_contingencia'):
                    print('Max: Aguarde, vou transferir para um atendente.')
                    print('[Sistema]: Transferindo...')
                    break

                if resultado['motivo'] == 'grounding_falhou':
                    print('Max: Não tenho essa informação específica no momento, vou te transferir para um atendente humano que pode te ajudar melhor.')
                    print('[Sistema]: Transferindo...')
                    break

                print(f"Max: {resultado['reply']}")
                print()


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument('--experimental-b', action='store_true',
                        help='Usa B experimental com o classificador unificado de entrada.')
    main(roteamento_entrada=parser.parse_args().experimental_b)
