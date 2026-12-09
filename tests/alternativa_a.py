"""Contrato de transporte e conversão exclusivos do experimento A."""
import json
import re
from enum import Enum

from pydantic import BaseModel, ConfigDict, StrictBool, ValidationError, model_validator

from verificacao_llm import VerificacaoInformacao, _descricao_outro_para_log


class Fato(str, Enum):
    TIPO = 'tipo_destino'
    REGIAO = 'regiao'
    PAIS = 'pais_destino'
    POSTAGEM = 'confirmacao_postagem'
    EXTRAVIO = 'confirmacao_formal_extravio'
    OUTRO = 'outro'


class Aspecto(str, Enum):
    EXISTENCIA = 'existencia'
    MARCO = 'marco_temporal'
    CONDICIONAL = 'existencia_e_marco_condicional'


class Requisito(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    fato: Fato
    aspecto: Aspecto | None
    rotulo_outro: str | None

    @model_validator(mode='after')
    def validar_combinacao(self):
        if self.fato is Fato.OUTRO:
            if not self.rotulo_outro:
                raise ValueError('outro_sem_rotulo')
        elif self.rotulo_outro is not None:
            raise ValueError('rotulo_sem_outro')
        if self.fato is Fato.POSTAGEM and self.aspecto is None:
            raise ValueError('postagem_sem_aspecto')
        if self.fato is Fato.EXTRAVIO and self.aspecto is not Aspecto.EXISTENCIA:
            raise ValueError('extravio_exige_existencia')
        if self.fato in (Fato.TIPO, Fato.REGIAO, Fato.PAIS) and self.aspecto is not None:
            raise ValueError('geografia_com_aspecto')
        return self


class DecisaoASemPendencia(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    informacao_suficiente: StrictBool
    requisitos: list[Requisito]
    mensagem_esclarecimento: str | None

    @model_validator(mode='after')
    def validar_coerencia(self):
        chaves = [(r.fato, r.rotulo_outro.casefold() if r.rotulo_outro else None) for r in self.requisitos]
        if len(set(chaves)) != len(chaves):
            raise ValueError('fato_duplicado')
        if self.informacao_suficiente:
            if self.requisitos or self.mensagem_esclarecimento is not None:
                raise ValueError('suficiente_com_requisitos_ou_mensagem')
        elif not self.requisitos or not self.mensagem_esclarecimento:
            raise ValueError('insuficiente_sem_requisitos_ou_mensagem')
        return self


class DecisaoAComPendencia(DecisaoASemPendencia):
    continua_assunto_anterior: StrictBool


class PerdaConversao(ValueError):
    pass


def evidenciar_texto(texto):
    if texto is None or len(texto) > 500:
        return None
    texto = _descricao_outro_para_log(texto)
    return re.sub(r'(?i)https?://\S+|\b\d{4,}\b', '[omitido]', texto)


def converter(saida, tem_pendencia):
    if tem_pendencia != isinstance(saida, DecisaoAComPendencia):
        raise PerdaConversao('continuidade_incompativel')
    categorias = []
    rotulos = []
    for r in saida.requisitos:
        if r.fato is Fato.EXTRAVIO:
            categorias.append('outro')
            rotulos.append('confirmação formal de extravio pela transportadora')
        elif r.fato is Fato.OUTRO:
            categorias.append('outro')
            rotulos.append(r.rotulo_outro)
        else:
            categorias.append(r.fato.value)
    if len(rotulos) > 1:
        raise PerdaConversao('colisao_outro_interno')
    try:
        return VerificacaoInformacao.model_validate({
            'informacao_suficiente': saida.informacao_suficiente, 'dados_faltantes': categorias,
            'descricao_outro': rotulos[0] if rotulos else None,
            'mensagem_esclarecimento': saida.mensagem_esclarecimento,
            'continua_assunto_anterior': saida.continua_assunto_anterior if tem_pendencia else None,
        })
    except ValidationError:
        raise PerdaConversao('validacao_interna') from None


def verificar(llm, pergunta, pendencia, template):
    schema = DecisaoAComPendencia if pendencia else DecisaoASemPendencia
    continuidade = (
        'Com pendência, use continua_assunto_anterior=true para complemento ou correção, '
        'priorizando a correção mais recente. Use false para novo assunto e avalie só a mensagem atual.'
        if pendencia else 'Sem pendência, avalie somente a mensagem atual.')
    entrada = json.dumps({'pendencia': list(pendencia), 'mensagem_atual': pergunta}, ensure_ascii=False)
    resultado = llm.with_structured_output(schema, method='function_calling', strict=True).invoke(
        template.format(continuidade=continuidade, entrada=entrada))
    if resultado is None:
        raise ValueError('O modelo não retornou a verificação estruturada')
    return resultado
