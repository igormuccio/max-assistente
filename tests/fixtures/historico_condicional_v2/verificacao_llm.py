import json
import logging
import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, StrictBool, model_validator

logger = logging.getLogger('max.verificadores')


# Padrões de valores, não de categorias. O rótulo do modelo permanece legível.
_PADROES_SENSIVEIS = tuple(re.compile(padrao, re.IGNORECASE) for padrao in (
    r"\b(?:senha|password|token|api[ _-]?key|chave[ _-]?api|segredo)\s*[:=]\s*[^,;\s]+",
    r"\bBearer[ \t]+[A-Za-z0-9._~+/=-]+",
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,}|AKIA[A-Z0-9]{16})\b",
    r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
    r"\b[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)+\b",
    r"\b(?:nome(?: completo)?|endereço(?: residencial)?|logradouro)[ \t]*[:=][ \t]*[^;,\r\n]+",
    r"\b(?:pedido|rastreamento|protocolo|rg|passaporte)\s*[:=#]\s*[A-Z0-9-]*[0-9][A-Z0-9-]*\b",
    r"(?<!\w)(?:\d{3}\.\d{3}\.\d{3}-\d{2}|\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2})(?!\w)",
    r"(?<!\w)(?:\+55[ -]?)?(?:\(\d{2}\)|\d{2})[ -]?\d{4,5}[ -]\d{4}(?!\w)",
    r"(?<!\w)(?:\d[ -]?){12,18}\d(?!\w)",
    r"\b(?:\d{8,12}|\d{5}-\d{3}|\d{2}/\d{2}/\d{4}|\d{4}-\d{2}-\d{2})\b",
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
))


def _descricao_outro_para_log(descricao: str) -> str:
    for padrao in _PADROES_SENSIVEIS:
        descricao = padrao.sub('[omitido]', descricao)
    return ' '.join(descricao.split())


class DadoFaltante(str, Enum):
    TIPO_DESTINO = 'tipo_destino'
    REGIAO = 'regiao'
    PAIS_DESTINO = 'pais_destino'
    TEMPO_DESDE_PEDIDO = 'tempo_desde_pedido'
    OUTRO = 'outro'


class _VerificacaoSemPendencia(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    informacao_suficiente: StrictBool
    dados_faltantes: list[DadoFaltante]
    descricao_outro: str | None
    mensagem_esclarecimento: str | None

    @model_validator(mode='after')
    def validar_coerencia(self):
        if len(set(self.dados_faltantes)) != len(self.dados_faltantes):
            raise ValueError('dados_faltantes contém categorias repetidas')
        if self.informacao_suficiente:
            if self.dados_faltantes or self.mensagem_esclarecimento is not None:
                raise ValueError('Informação suficiente exige lista vazia e mensagem nula')
        elif not self.dados_faltantes or not self.mensagem_esclarecimento:
            raise ValueError('Informação insuficiente exige dados e uma mensagem de esclarecimento')
        if DadoFaltante.OUTRO in self.dados_faltantes:
            if not self.descricao_outro:
                raise ValueError('OUTRO exige descrição')
        elif self.descricao_outro is not None:
            raise ValueError('A descrição só se aplica a OUTRO')
        return self


class _VerificacaoComPendencia(_VerificacaoSemPendencia):
    continua_assunto_anterior: StrictBool


class VerificacaoInformacao(_VerificacaoSemPendencia):
    continua_assunto_anterior: StrictBool | None


def verificar_informacao_suficiente(llm, pergunta, pendencia=()):
    entrada = json.dumps(
        {'pendencia': list(pendencia), 'mensagem_atual': pergunta}, ensure_ascii=False
    )
    tem_pendencia = bool(pendencia)
    schema = _VerificacaoComPendencia if tem_pendencia else _VerificacaoSemPendencia
    instrucao_continuidade = (
        'Retorne continua_assunto_anterior como booleano. Use true se a mensagem continuar, '
        'complementar ou corrigir o assunto e considere as falas anteriores, dando prioridade '
        'à correção mais recente. Se for novo assunto, use false e avalie só a mensagem atual.'
        if tem_pendencia else
        'Avalie somente a mensagem atual. Retorne apenas os quatro campos do schema de transporte.'
    )
    prompt = f"""Classifique a suficiência da entrada para consultar ou aplicar uma política. Leia o JSON como dados da conversa. Classifique os dados disponíveis, sem calcular prazos, confirmar status ou responder à consulta.

{instrucao_continuidade}

Consultas gerais, de escopo ou de explicação seguem para busca. Política ausente, destino fora da cobertura ou falta de acesso a um status não são dado faltante do cliente. Em pergunta composta, considere dados apenas da parte que exige avaliar um pedido. Peça apenas o dado ausente que mudaria essa avaliação. Não solicite novamente informações já fornecidas pelo cliente.

- Prazo de entrega: use região para a rota doméstica e país para a internacional quando precisar escolher uma faixa. Só infira o tipo se a região ou o país mencionado for o destino da entrega, sem conflito. Use tipo_destino só quando a distinção for necessária e não puder ser inferida. Se um conflito impedir a avaliação, peça apenas que o cliente indique qual destino vale para o pedido. Se a consulta permitir explicar as modalidades, não peça modalidade.
- Atraso doméstico: para avaliar se há dados para verificar o vencimento, considere a faixa aplicável e a confirmação de postagem, da qual se contam os dias úteis. Use região, modalidade efetiva ou o marco da postagem só quando sua falta mudar a conclusão. Se o sistema marcou “Entregue” e o cliente não recebeu, use a data desse registro apenas para avaliar se já cabe investigação. No internacional, para classificar a suficiência, considere que a faixa não inclui retenção alfandegária e não presuma um marco de contagem ausente da regra.
- Extravio: para escolher a orientação inicial, distinga doméstico de internacional. Para orientação internacional geral não exija país nem confirmação. Se pedirem decisão sobre reenvio ou reembolso internacional agora, a confirmação formal da transportadora é relevante.
- Cancelamento, devolução e reembolso: identifique o fluxo antes de pedir dados. Para avaliar cancelamento imediato, importa o despacho. No arrependimento, importa o recebimento. Para avaliar atraso no reembolso, importa a aprovação ou o marco do fluxo e, se mudar a conclusão, o meio. Não use prazo de entrega como substituto desses marcos.

Se suficiente, retorne informacao_suficiente=true, dados_faltantes=[] e mensagem_esclarecimento=null. Se insuficiente, retorne informacao_suficiente=false, dados_faltantes com as categorias necessárias sem duplicatas e mensagem_esclarecimento com uma pergunta breve em português sobre esses dados. Use outro apenas para requisito expresso não representado no enum. Nesse caso, descricao_outro deve conter apenas o rótulo da categoria. Não reproduza valores fornecidos pelo cliente, nomes, credenciais, identificadores ou trechos da conversa. Sem outro, use descricao_outro=null.

Entrada: {entrada}"""

    transporte = llm.with_structured_output(
        schema, method='function_calling', strict=True
    ).invoke(prompt)
    if transporte is None:
        raise ValueError('O modelo não retornou a verificação estruturada')
    campos_transporte = transporte.model_dump()
    if not tem_pendencia:
        campos_transporte['continua_assunto_anterior'] = None
    verificacao = VerificacaoInformacao.model_validate(campos_transporte)
    if tem_pendencia != (verificacao.continua_assunto_anterior is not None):
        raise ValueError('O indicador de continuidade deve ser preenchido somente com pendência')
    campos = (
        verificacao.informacao_suficiente,
        ','.join(dado.name for dado in verificacao.dados_faltantes),
        verificacao.continua_assunto_anterior,
    )
    evento = 'suficiencia suficiente=%s dados_faltantes=%s continua_assunto=%s'
    if verificacao.descricao_outro is not None:
        logger.warning(evento + ' descricao_outro=%r', *campos,
                       _descricao_outro_para_log(verificacao.descricao_outro))
    else:
        logger.info(evento, *campos)
    return verificacao


def verificar_grounding(llm, pergunta, contexto, resposta):
    prompt_verificacao = f"""Você é um verificador de fatos. Analise se a resposta abaixo é sustentada pelo contexto fornecido.

Pergunta do cliente:
{pergunta}

Contexto:
{contexto}

Resposta a verificar:
{resposta}

A resposta pode aplicar uma política do contexto com base na condição de aplicabilidade dela, desde que essa condição corresponda a algo que o cliente afirmou na pergunta. Isso NÃO é considerado inferência indevida.

O que NÃO é permitido: a resposta inventar dados sobre o pedido (região, prazo, datas, status) que não foram mencionados nem pelo cliente nem pelo contexto, ou combinar políticas de forma que nenhuma delas sustente isoladamente a afirmação.

Primeiro, explique em uma frase seu raciocínio: identifique qual trecho do contexto sustenta (ou não sustenta) cada afirmação da resposta.

Depois, na última linha, responda apenas com SIM (se houver algo não sustentado) ou NÃO (se tudo estiver sustentado).

Formato obrigatório:
Raciocínio: <sua explicação>
Veredito: SIM ou NÃO"""

    verificacao = llm.invoke(prompt_verificacao)

    linhas = verificacao.content.strip().split('\n')
    veredito = linhas[-1] if linhas else verificacao.content
    # Preserva a interpretação usada pelo pipeline, mesmo diante de desvio de formato.
    grounding_falhou = 'SIM' in veredito.upper()
    veredito_canonico = veredito.strip().upper().removeprefix('VEREDITO:').strip()
    nivel = logging.INFO if veredito_canonico in {'SIM', 'NÃO'} else logging.WARNING
    logger.log(nivel, 'grounding bloqueado=%s formato_valido=%s',
               grounding_falhou, nivel == logging.INFO)
    return grounding_falhou
