"""Transporte isolado do diagnóstico none/medium. Mantém o adaptador histórico intacto."""
import json
import re
from time import monotonic

from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from diagnostico_transporte import diagnosticar, projetar
from transporte_experimental_responses import FalhaTecnicaResponses, RejeicaoResponses

LIMITE_SAIDA = 8192
TIMEOUT = 90


class TransporteResponses:
    def __init__(self, cliente, esforco):
        if esforco not in ('none', 'medium'):
            raise ValueError('Esforço fora do protocolo')
        self.cliente = cliente
        self.esforco = esforco
        self.metadados = {}
        self.projecao = {}
        self.usado = False

    def with_structured_output(self, schema, *, method, strict):
        if method != 'function_calling' or strict is not True:
            raise ValueError('Ferramenta fora do protocolo')
        ferramenta = convert_to_openai_tool(schema, strict=True)['function']

        class Invocacao:
            def invoke(_, prompt):
                return self.invocar(prompt, schema, ferramenta)

        return Invocacao()

    def invocar(self, prompt, schema, ferramenta):
        if self.usado:
            raise FalhaTecnicaResponses('segundo_envio_bloqueado')
        self.usado = True
        cliente = self.cliente.with_options(max_retries=0, timeout=TIMEOUT)
        bruto = cliente.responses.with_raw_response.create(
            model='gpt-6-luna', input=prompt, reasoning={'effort': self.esforco},
            tools=[{'type': 'function', **ferramenta}],
            tool_choice={'type': 'function', 'name': ferramenta['name']},
            parallel_tool_calls=False, stream=False, store=False,
            service_tier='default', max_output_tokens=LIMITE_SAIDA,
        )
        self.metadados.update(status=bruto.status_code, requisicao_id=bruto.headers.get('x-request-id'))
        try:
            resposta = bruto.parse()
            if not isinstance(resposta.output, list) or not isinstance(resposta.model, str):
                raise TypeError
            uso = resposta.usage
        except (ValueError, TypeError, AttributeError):
            raise FalhaTecnicaResponses('envelope_responses_invalido') from None
        detalhes = resposta.incomplete_details
        motivo = detalhes.reason if detalhes else None
        status = resposta.status
        self.metadados.update({
            'modelo_retornado': resposta.model, 'resposta_id': resposta.id,
            'snapshot': resposta.model if re.search(r'\d{4}-\d{2}-\d{2}$', resposta.model) else None,
            'fingerprint': getattr(resposta, 'system_fingerprint', None),
            'tier_retornado': resposta.service_tier, 'status_resposta': status,
            'motivo_incompleta': motivo if motivo in ('max_output_tokens', 'content_filter')
            else 'outro' if motivo is not None else None,
            'tokens_entrada': uso.input_tokens if uso else None,
            'tokens_saida': uso.output_tokens if uso else None,
            'tokens_total': uso.total_tokens if uso else None,
            'tokens_cache': uso.input_tokens_details.cached_tokens
            if uso and uso.input_tokens_details else None,
            'tokens_raciocinio': uso.output_tokens_details.reasoning_tokens
            if uso and uso.output_tokens_details else None,
        })
        if status == 'incomplete':
            codigo = 'truncamento_limite_saida' if motivo == 'max_output_tokens' else 'resposta_incompleta'
            raise RejeicaoResponses('resposta', codigo, 'resposta_completa_obrigatoria')
        if status != 'completed' or resposta.error is not None:
            raise FalhaTecnicaResponses('status_responses_inesperado')
        chamadas = [item for item in resposta.output if item.type == 'function_call']
        if len(chamadas) != 1:
            codigo = 'ferramenta_ausente' if not chamadas else 'quantidade_ferramentas_invalida'
            raise RejeicaoResponses('parsing', codigo, 'uma_ferramenta_obrigatoria')
        chamada = chamadas[0]
        if chamada.name != ferramenta['name']:
            raise RejeicaoResponses('parsing', 'ferramenta_inesperada', 'ferramenta_selecionada_obrigatoria')
        if chamada.status not in (None, 'completed'):
            raise RejeicaoResponses('parsing', 'ferramenta_incompleta', 'ferramenta_completa_obrigatoria')
        try:
            campos = json.loads(chamada.arguments)
        except (TypeError, ValueError, RecursionError):
            raise RejeicaoResponses('parsing', 'argumentos_json_invalidos', 'objeto_json_obrigatorio') from None
        if not isinstance(campos, dict):
            raise RejeicaoResponses('parsing', 'argumentos_nao_objeto', 'objeto_json_obrigatorio')
        self.projecao = projetar(campos)
        dados = campos.get('dados_faltantes')
        if isinstance(dados, list):
            for i, dado in enumerate(dados):
                if dado == 'tempo_desde_pedido':
                    self.projecao['dados_faltantes'][i] = dado
                elif dado == 'confirmacao_postagem':
                    self.projecao['dados_faltantes'][i] = 'categoria_invalida'
        return schema.model_validate(campos)

    def avaliar(self, verificar, registro, turno):
        """Pontua uma classificação. Falhas técnicas sobem ao coletor para interrupção."""
        inicio = monotonic()
        try:
            resposta = verificar(self, turno['pergunta'], tuple(turno['pendencia']))
        except RejeicaoResponses as erro:
            registro.update(resultado='estrutural', diagnostico=erro.diagnostico)
        except (ValidationError, OutputParserException, ValueError) as erro:
            registro.update(resultado='estrutural', diagnostico=diagnosticar(erro, {}))
        else:
            registro.update(resultado='valida', saida=resposta.model_dump(mode='json'))
        finally:
            registro.update(self.metadados, projecao_transporte=self.projecao,
                            latencia_ms=(monotonic() - inicio) * 1000)
        return registro
