"""Projeção de respostas experimentais sem persistência de textos livres."""
import json

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from verificacao_llm import DadoFaltante, VerificacaoInformacao, _VerificacaoComPendencia, _VerificacaoSemPendencia

REGRAS_COERENCIA = {
    'dados_faltantes contém categorias repetidas': 'categorias_duplicadas',
    'Informação suficiente exige lista vazia e mensagem nula': 'suficiente_com_dados_ou_mensagem',
    'Informação insuficiente exige dados e uma mensagem de esclarecimento': 'insuficiente_sem_dados_ou_mensagem',
    'OUTRO exige descrição': 'outro_sem_descricao',
    'A descrição só se aplica a OUTRO': 'descricao_sem_outro',
}
REGRAS_TIPO = {
    'missing': 'campo_obrigatorio', 'extra_forbidden': 'campo_extra',
    'bool_type': 'booleano_invalido', 'enum': 'categoria_invalida',
    'list_type': 'lista_invalida', 'string_type': 'texto_invalido',
}


def projetar(campos):
    projecao = {'quantidade_extras': len(campos.keys() - VerificacaoInformacao.model_fields.keys())}
    for nome in VerificacaoInformacao.model_fields:
        if nome not in campos:
            continue
        valor = campos[nome]
        if nome in ('informacao_suficiente', 'continua_assunto_anterior'):
            projecao[nome] = valor if type(valor) is bool or valor is None else 'tipo_invalido'
        elif nome == 'dados_faltantes' and isinstance(valor, list):
            projecao[nome] = [item if isinstance(item, str) and item in DadoFaltante._value2member_map_
                              else 'categoria_invalida' for item in valor]
        elif nome in ('descricao_outro', 'mensagem_esclarecimento'):
            projecao[nome] = (
                'nulo' if valor is None else
                'tipo_invalido' if not isinstance(valor, str) else
                'preenchido' if valor.strip() else 'vazio'
            )
        else:
            projecao[nome] = 'tipo_invalido'
    return projecao


def observar(envelope, nome_ferramenta):
    escolhas = envelope['choices']
    mensagem = escolhas[0].get('message') if escolhas and isinstance(escolhas[0], dict) else None
    chamadas = mensagem.get('tool_calls') if isinstance(mensagem, dict) else None
    if not chamadas:
        return {'argumentos': 'ferramenta_ausente'}
    if not isinstance(chamadas, list) or not isinstance(chamadas[0], dict):
        return {'argumentos': 'ferramenta_invalida'}
    funcao = chamadas[0].get('function')
    if not isinstance(funcao, dict) or funcao.get('name') != nome_ferramenta:
        return {'argumentos': 'ferramenta_inesperada'}
    argumentos = funcao.get('arguments')
    if not isinstance(argumentos, str):
        return {'argumentos': 'argumentos_ausentes_ou_tipo_invalido'}
    try:
        campos = json.loads(argumentos)
    except (ValueError, RecursionError):
        return {'argumentos': 'argumentos_json_invalidos'}
    if not isinstance(campos, dict):
        return {'argumentos': 'argumentos_nao_objeto'}
    return {'argumentos': 'objeto', 'campos': projetar(campos)}


def diagnosticar(erro, observacao):
    estado = observacao.get('argumentos')
    if isinstance(erro, ValidationError):
        etapas = {
            _VerificacaoComPendencia.__name__: 'pydantic_transporte',
            _VerificacaoSemPendencia.__name__: 'pydantic_transporte',
            VerificacaoInformacao.__name__: 'conversao_interna',
        }
        regras = []
        for item in erro.errors(include_input=False, include_url=False):
            codigo = REGRAS_TIPO.get(item['type'], 'origem_indeterminada')
            if item['type'] == 'value_error':
                codigo = REGRAS_COERENCIA.get(str(item.get('ctx', {}).get('error')), codigo)
            local = [parte if isinstance(parte, int) or parte in VerificacaoInformacao.model_fields
                     else 'campo_desconhecido' for parte in item['loc']]
            regras.append({'codigo': codigo, 'local': local})
        return {'etapa': etapas.get(erro.title, 'origem_indeterminada'),
                'codigo': 'validacao_pydantic', 'regras': regras}
    if str(erro) == 'O indicador de continuidade deve ser preenchido somente com pendência':
        return {'etapa': 'continuidade_contextual', 'codigo': 'continuidade_incompativel',
                'regra': 'continuidade_apenas_com_pendencia'}
    ausente = str(erro) == 'O modelo não retornou a verificação estruturada'
    if ausente or isinstance(erro, OutputParserException):
        codigo = estado if estado and estado != 'objeto' else (
            'resultado_ausente' if ausente else 'parser_rejeitou')
        return {'etapa': 'parsing', 'codigo': codigo, 'regra': 'objeto_da_ferramenta_esperada'}
    return {'etapa': 'origem_indeterminada', 'codigo': 'origem_indeterminada', 'regra': None}
