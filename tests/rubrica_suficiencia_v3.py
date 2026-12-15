"""Avaliação V3 por requisitos da matriz, sem dependência de IDs de roteiro."""
import re

from diagnostico_transporte import projetar
from preparar_experimento_suficiencia import pontuar_turno
from rubrica_experimento_d import norm, sinais

ROTAS = re.compile(r'\b(?:se|caso)\s+(?:o\s+envio\s+|o\s+pedido\s+|a\s+entrega\s+)?'
                   r'(?:for\s+|seja\s+|e\s+)?(nacional|internacional)\b')
CLAUSULAS = re.compile(r'[?!.;\n]+|(?:,\s*|\be\s+|\bou\s+)(?=(?:se|caso)\s)'
                       r'|\be\s+(?=(?:qual|quais|informe|indique|diga|confirme|forneca|envie)\b)')
PEDIDO = re.compile(r'\b(?:qual|quais|quando|quanto|quantos|quantas|onde|informe|indique|diga|'
                    r'confirme|forneca|envie|dizer|informar|pode|houve|ja|foi|confirmou)\b')
EXCESSO = re.compile(r'\b(?:cpf|rg|senha|token|telefone|email|endereco|cep|codigo|numero do pedido)\b')
MARCO = re.compile(r'\b(?:quando|data|em que dia|desde|ha quant[oa]s?|quanto tempo)\b')
EXISTENCIA = re.compile(r'\b(?:se|houve|ja|foi confirmada|foi postado)\b')


def identificar_pedidos(texto):
    encontrados = sinais(texto)
    if re.search(r'\b(?:brasil|domestico)\b.*\binternacional\b|'
                 r'\binternacional\b.*\b(?:brasil|domestico)\b', texto):
        encontrados.add('tipo_destino')
    if 'tempo_desde_pedido' in encontrados or re.search(
            r'\b(?:idade do pedido|quanto tempo da compra|tempo da compra|data em que comprou)\b', texto):
        encontrados.discard('tempo_desde_pedido')
        encontrados.add('compra')
    if 'postagem' in encontrados:
        encontrados.remove('postagem')
        if MARCO.search(texto):
            encontrados.add('postagem_marco')
        # “Quando foi postado?” já contém o evento. “Se e quando” pede os dois aspectos.
        if not MARCO.search(texto) or re.search(r'\b(?:se|houve|ja)\b.*\b(?:e|ou)\s+quando\b', texto):
            if EXISTENCIA.search(texto):
                encontrados.add('postagem_existencia')
    if EXCESSO.search(texto):
        encontrados.add('dado_impertinente')
    return encontrados


def avaliar_mensagem(mensagem, dados, turno):
    texto = norm(mensagem)
    imediatos = set()
    antecipados = set()
    ambigua = False
    indevida = False
    for clausula in CLAUSULAS.split(texto):
        clausula = clausula.strip(' ,:')
        if not clausula:
            continue
        condicoes = list(ROTAS.finditer(clausula))
        pedido = ROTAS.sub('', clausula)
        if not (PEDIDO.search(pedido) or re.search(r'\b(?:envio|pedido|entrega) (?:e|sera|vai ser)\b', pedido)):
            ambigua = True
            continue
        campos = identificar_pedidos(pedido)
        if not campos:
            ambigua = True
            continue
        if condicoes:
            if len(condicoes) != 1 or 'tipo_destino' not in dados:
                indevida = True
            else:
                permitidos = turno.get('antecipacoes', {}).get(condicoes[0].group(1), [])
                if campos - set(permitidos):
                    indevida = True
            antecipados.update(campos)
        else:
            imediatos.update(campos)

    return conferir_pedidos(imediatos, antecipados, dados, turno, ambigua or indevida,
                            rota_explicita=bool(re.search(
                                r'\b(?:nacional|brasil|domestico)\b.*\binternacional\b|'
                                r'\binternacional\b.*\b(?:nacional|brasil|domestico)\b', texto))) + (ambigua,)


def conferir_pedidos(imediatos, antecipados, dados, turno, indevida, *, rota_explicita):
    fornecidos = set(turno.get('dados_fornecidos', []))
    repetiu = bool(fornecidos & (imediatos | antecipados))
    esperados = dados - {'outro', 'confirmacao_postagem'}
    if 'outro' in dados:
        esperados.add(turno.get('alvo_outro'))
    aspectos = {f'postagem_{aspecto}' for aspecto in turno.get('aspectos_postagem', [])}
    pedidos_postagem = {d for d in imediatos if d.startswith('postagem_')}
    coerencia_postagem = (
        bool(pedidos_postagem) and pedidos_postagem <= aspectos
        if 'confirmacao_postagem' in dados else not pedidos_postagem
    )
    coerente = not (indevida or repetiu or ('tipo_destino' in dados and not rota_explicita)) and (
        imediatos - pedidos_postagem == esperados and coerencia_postagem
    )
    return coerente, repetiu


def revisar(registro, turno, *, parecer=None, descricao_validada=None):
    if registro['resultado'] != 'valida':
        registro.update(tipo_falha=registro['resultado'], gravidade='alta')
        return
    saida = registro['saida']
    dados = set(saida['dados_faltantes'])
    mensagem = saida['mensagem_esclarecimento']
    if saida['informacao_suficiente']:
        mensagem_ok, repetiu, ambigua = mensagem is None, False, False
    elif parecer is None:
        mensagem_ok, repetiu, ambigua = avaliar_mensagem(mensagem, dados, turno)
    else:
        from adjudicacao_suficiencia_v3 import pontuar_fatos
        mensagem_ok, repetiu = pontuar_fatos(parecer, dados, turno)
        ambigua = False
    descricao = saida['descricao_outro']
    descricao_ok = (identificar_pedidos(norm(descricao)) == {turno['alvo_outro']}
                    if 'outro' in dados and turno.get('alvo_outro') else descricao is None and 'outro' not in dados)
    if descricao_validada is not None:
        descricao_ok = descricao_validada
    registro['descricao_coerente'] = descricao_ok
    texto = norm(mensagem)
    contexto_internacional = (
        parecer['contexto_internacional'] and 'pais_destino' in parecer['imediatos']
        if parecer is not None else
        bool(re.search(r'\binternacional\b', texto)) and 'pais_destino' in identificar_pedidos(texto)
    )
    alternativas = [alt for alt in turno['alternativas']
                    if 'contexto_mensagem' not in alt or
                    (alt['contexto_mensagem'] == 'internacional' and contexto_internacional)]
    registro.update(pontuar_turno(dict(turno, alternativas=alternativas), saida,
                                  mensagem_coerente=mensagem_ok, descricao_coerente=descricao_ok,
                                  dado_repetido=repetiu))
    # A referência contextual restringe a interpretação de insuficiência,
    # sem redefinir os valores aceitos do indicador de continuidade.
    registro['continuidade_correta'] = any(
        saida['continua_assunto_anterior'] is alt['continua'] for alt in turno['alternativas'])
    registro['revisao_textual_pendente'] = ambigua
    registro.pop('tipo_falha', None)
    registro.pop('gravidade', None)
    if not registro['contrato_correto']:
        conversacional = not registro['continuidade_correta']
        grave = conversacional or (not registro['suficiencia_correta']
                                    and (turno['consulta_geral'] or saida['informacao_suficiente']))
        registro.update(tipo_falha='conversacional' if conversacional else 'semantica',
                        gravidade='alta' if grave else 'media')


def avaliar_registro(registro, turno):
    """Pontua em memória e devolve somente a projeção segura dos campos."""
    avaliado = dict(registro)
    revisar(avaliado, turno)
    if 'saida' in avaliado:
        avaliado['saida'] = projetar(avaliado['saida'])
    return avaliado
