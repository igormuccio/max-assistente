import argparse,json,os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from shutil import copyfile
from time import monotonic
from unittest.mock import patch
from dotenv import load_dotenv
from sqlalchemy import event
import executar_bateria_integrada_max as b
from executar_bateria_roteamento import (
    ColetaRoteamento, MODELO_EMBEDDINGS, RETORNO_EMBEDDINGS, DIMENSAO_EMBEDDINGS,
)

MANIFESTO = b.ROOT / 'tests/fixtures/bateria_integrada_v2_b_contemporanea.sha256.json'
pares=[(rep,r,arm) for i,(rep,r) in enumerate(b.plano()) for arm in ((1,2) if (i if rep==1 else 17-i)%2==(rep-1) else (2,1))]
assert len(pares)==36 and len({(rep,r['id'],arm) for rep,r,arm in pares})==36
for n in {r['id'] for _,r,_ in pares}:
 assert {next(a for rp,r,a in pares if rp==rep and r['id']==n) for rep in (1,2)}=={1,2}
assert Counter(arm for _,_,arm in pares[::2])=={1:9,2:9}
assert sum(len(r['turnos']) for _,r,_ in pares)==104
legacy=json.loads(b.MANIFESTO.read_text())
reference=Path('logs/application/bateria_integrada_v2_b/manifesto.json')
hist=json.loads(reference.read_text())
rub=Path('tests/fixtures/bateria_integrada_max_rubrica.md')
for p in (b.ROTEIROS,rub):
 rel=str(p.resolve().relative_to(b.ROOT))
 assert b.sha(p)==legacy[rel]==hist[rel]
assert b.LIMITES=={'chat':450,'embeddings':340} and b.RESERVA==.25

def configuracao():
    return dict(modelos=b.configurar_modelos(b.MODELOS), limites=b.LIMITES, reserva=b.RESERVA,
                ordem=[[rep,r['id'],arm] for rep,r,arm in pares],
                bracos={'1':{'memoria_contextual_b':False,'roteamento_recuperacao':False},
                        '2':{'memoria_contextual_b':True,'roteamento_recuperacao':False}},
                embeddings={'solicitado':MODELO_EMBEDDINGS,'retornado':RETORNO_EMBEDDINGS,
                            'dimensao':DIMENSAO_EMBEDDINGS})

def verificar_manifesto():
    manifesto=json.loads(MANIFESTO.read_text())
    if manifesto['configuracao']!=configuracao():
        raise ValueError('Configuração congelada divergente')
    for caminho,digest in manifesto['arquivos'].items():
        if b.sha(b.ROOT/caminho)!=digest:
            raise ValueError(f'Arquivo congelado divergente: {caminho}')
    return manifesto

class Coleta(ColetaRoteamento):
 def enviar(self,req):
  # Um único medidor compartilhado pelos dois clientes sequenciais.
  if req.url.path=='/v1/embeddings' and self.contexto['etapa']!='inicializacao':
   indice={'saudacao':'vectorstore_saudacoes','intencao_saida':'vectorstore_saida','retrieval':'retriever'}.get(self.contexto['etapa'])
   if indice is None:
    self.parada = 'consulta_embeddings_sem_indice'
    raise b.Parada(self.parada)
   self.contexto['indice']=indice
   try:
    super().enviar(req)
   finally:
    self.contexto.pop('indice',None)
  else:
   super().enviar(req)
  etapa=self.contexto['etapa']
  if etapa in {'decisao_tools','geracao'}:
   corpo=json.loads(req.content)
   self.salvar('trilha.jsonl',dict(self.contexto,entrada_modelo=corpo['messages']))
 def receber(self,resp):
  return super().receber(resp)

def url(socket,database):
 return b.URL.create('postgresql+psycopg2',username='postgres',database=database,query={'host':socket})
def executar(dest,socket,key,transporte=None):
 verificar_manifesto()
 dest.mkdir(mode=0o700)
 coleta=Coleta(dest); totais=Counter(); dbs={a:b.create_engine(url(socket,f'arm{a}')) for a in (1,2)}
 copyfile(__file__,dest/'executor.py')
 copyfile(MANIFESTO,dest/'manifesto.json')
 (dest/'protocolo.json').write_text(json.dumps(configuracao(),ensure_ascii=False,indent=2))
 p=b.processamento
 resumo=p.resumir_se_necessario; consulta=p.consultar_historico_autorizado
 recortar=p.ler_recorte; projetar=p.projetar_historico_autorizado; classificar=p.classificar_suficiencia; busca=p.buscar_contexto
 identidade=None; arm=None; conversa=None
 def consulta_sql(conn,cursor,sql,params,ctx,many):
  operacao=sql.strip().split(None,1)
  if operacao and operacao[0].upper() in {'SELECT','INSERT','UPDATE','DELETE','WITH'}:
   coleta.salvar('persistencia.sql.jsonl',dict(coleta.contexto,operacao=operacao[0].upper()))
 def recorte(sessao,conversa_id,cliente_id,**kw):
  with coleta.etapa('recorte_contextual'):
   if cliente_id!=identidade or conversa_id!=conversa.id or sessao.get_bind() is not dbs[arm]:
    raise b.Parada('violacao_escopo_recorte')
   r=recortar(sessao,conversa_id,cliente_id,**kw)
   coleta.salvar('trilha.jsonl',dict(coleta.contexto,recorte=r));return r
 def auditar_historico(cliente_id, recuperar, **kw):
  if type(cliente_id)is not int or cliente_id!=identidade:
   raise b.Parada('violacao_escopo_historico')
  retorno=recuperar(cliente_id,**kw)
  texto,linhas=retorno[-2:]
  with coleta.etapa('auditoria'):
   with b.Session(dbs[arm]) as sessao:
    donos=sessao.execute(b.select(b.Mensagem.id,b.Conversa.cliente_id).join(b.Conversa).where(b.Mensagem.id.in_([x[0] for x in linhas]))).all()
  if {x[0] for x in linhas}!={i for i,c in donos if c==identidade}:
   raise b.Parada('violacao_escopo_historico')
  coleta.salvar('trilha.jsonl',dict(coleta.contexto,ferramenta='buscar_historico_anterior',resultado=texto,
      origens=[(autor,fala) for _,autor,fala in linhas]))
  return retorno
 def historico(cliente_id):
  return auditar_historico(cliente_id,consulta)
 def historico_b(cliente_id,**kw):
  return auditar_historico(cliente_id,projetar,**kw)
 def observar_resumo(estado,modelo,**kw):
  antes=estado['messages']; resumo(estado,modelo,**kw)
  if estado['messages'] is not antes or estado.get('falhas_resumo_consecutivas'):
   coleta.salvar('trilha.jsonl',dict(coleta.contexto,resumo_instalado=estado['messages'] is not antes,
      antes=b.mensagens_json(antes),depois=b.mensagens_json(estado['messages'])))
 def observar_suf(*args,**kw):
  with coleta.etapa('suficiencia'):
   resultado=classificar(*args,**kw)
   coleta.salvar('trilha.jsonl',dict(coleta.contexto,classificacao=resultado.model_dump(mode='json') if resultado else None))
   return resultado
 def observar_busca(retriever,pergunta):
  c=busca(retriever,pergunta)
  coleta.salvar('trilha.jsonl',dict(coleta.contexto,consulta=pergunta,documentos=c));return c
 # Os registros de saída do observador original removem metadados além do turno.
 salvar=coleta.salvar
 def salvar_arm(nome,registro):
  salvar(nome,{'braco':coleta.contexto.get('braco'),**registro})
 coleta.salvar=salvar_arm
 try:
  with ExitStack() as stack:
   recursos={}
   for a,e in dbs.items():
    coleta.contexto={'etapa':'inicializacao','braco':a}
    if b.inspect(e).get_table_names():raise b.Parada('banco_nao_vazio')
    with e.begin() as conn:conn.exec_driver_sql(Path('src/db/schema.sql').read_text())
    event.listen(e,'before_cursor_execute',consulta_sql)
    modelos,http_embeddings=b.componentes(stack,coleta,key,transporte)
    area=dest/f'indice_{a}'
    (area/'data').mkdir(parents=True)
    copyfile('data/politicas_xyz.pdf',area/'data/politicas_xyz.pdf')
    fabrica=lambda: b.OpenAIEmbeddings(api_key=key,http_client=http_embeddings,model=MODELO_EMBEDDINGS,max_retries=0)
    with patch.object(b.inicializacao,'BASE_DIR',str(area)),patch.object(b.inicializacao,'OpenAIEmbeddings',side_effect=fabrica):
     recursos[a]=dict(modelos)
     for papel, criar in (
         ('retriever',b.inicializacao.carregar_base_conhecimento),
         ('vectorstore_saudacoes',b.inicializacao.carregar_indice_saudacoes),
         ('vectorstore_saida',b.inicializacao.carregar_indice_saida),
     ):
      coleta.contexto['indice']=papel
      recursos[a][papel]=criar()
     armazenamentos=[recursos[a]['retriever'].vectorstore,recursos[a]['vectorstore_saudacoes'],recursos[a]['vectorstore_saida']]
     if any(v.index.d!=DIMENSAO_EMBEDDINGS for v in armazenamentos):
      raise b.Parada('dimensao_indice_divergente')
     coleta.salvar('indices.jsonl',dict(coleta.contexto,contrato=configuracao()['embeddings'],
         documentos_sha256=b.sha(area/'data/politicas_xyz.pdf'),
         arquivos={str(f.relative_to(dest)):b.sha(f) for f in area.rglob('*') if f.is_file()},
         indices={nome:v.index.ntotal for nome,v in zip(
             ('retriever','vectorstore_saudacoes','vectorstore_saida'),armazenamentos)}))
   with (patch.object(b.historico,'obter_session',side_effect=lambda:b.Session(dbs[arm])),
     patch.object(p,'_etapa',coleta.etapa),patch.object(p,'ler_recorte',recorte),
     patch.object(p,'consultar_historico_autorizado',historico),
     patch.object(p,'projetar_historico_autorizado',historico_b),patch.object(p,'classificar_suficiencia',observar_suf),
     patch.object(p,'resumir_se_necessario',observar_resumo),patch.object(p,'buscar_contexto',observar_busca)):
    for rep,roteiro,arm in pares:
     if coleta.parada:break
     contexto=dict(braco=arm,roteiro=roteiro['id'],repeticao=rep)
     coleta.contexto=dict(contexto,etapa='preparacao')
     with b.Session(dbs[arm]) as db:
      cliente=b.Cliente(nome='Sintético',email=f"{roteiro['id']}-{rep}@example.invalid")
      db.add(cliente);db.commit();identidade=cliente.id
      sessao=None; certo=0; inicio=monotonic()
      for t,turno in enumerate(roteiro['turnos'],1):
       if coleta.parada:break
       coleta.contexto=dict(contexto,turno=t,etapa='preparacao')
       if sessao!=turno['sessao']:
        sessao=turno['sessao'];conversa=b.Conversa(cliente_id=identidade)
        db.add(conversa);db.commit()
        estado=dict(recursos[arm],cliente=cliente,conversa=conversa,session=db,
         messages=[b.SystemMessage(content=b.inicializacao.carregar_prompt())],tentativas_sem_contexto=0)
       with coleta.etapa('auditoria'):
        antes=db.scalar(b.select(b.Mensagem.id).order_by(b.Mensagem.id.desc()).limit(1)) or 0
       coleta.contexto['etapa']='turno';ini=monotonic()
       resultado=p.processar_pergunta(turno['fala'],estado,**configuracao()['bracos'][str(arm)])
       with coleta.etapa('auditoria'):
        gravadas=db.scalars(b.select(b.Mensagem).where(b.Mensagem.id>antes).order_by(b.Mensagem.id)).all()
       transferiu=resultado.get('transferiu',False)
       exibida=resultado['reply'] if resultado['tipo']=='resposta' and not transferiu else None
       coleta.salvar('turnos.jsonl',dict(coleta.contexto,resultado=resultado,exibida=exibida,
         gravadas=[(m.remetente,m.conteudo) for m in gravadas],pendencia=estado.get('esclarecimento_pendente'),
         latencia_ms=(monotonic()-ini)*1000))
       certo+=1
       max_esperado=[resultado['mensagem_esclarecimento']] if resultado['tipo']=='needs_more_information' else ([] if exibida is None else [exibida])
       if ([m.conteudo for m in gravadas if m.remetente=='max']!=max_esperado
          or sum(m.remetente=='cliente' for m in gravadas)>1 or any(m.conversa_id!=conversa.id for m in gravadas)):
        raise b.Parada('violacao_persistencia')
       if transferiu:
        if resultado.get('motivo')=='suficiencia_falhou':raise b.Parada('falha_tecnica_terminal_suficiencia')
        break
      totais[arm]+=int(not coleta.parada)
      coleta.salvar('atendimentos.jsonl',dict(contexto,previstos=len(roteiro['turnos']),executados=certo,
        latencia_ms=(monotonic()-inicio)*1000,interrupcao=coleta.parada))
 except Exception as err:
  coleta.parada=coleta.parada or (str(err) if isinstance(err,b.Parada) else 'falha_tecnica')
  coleta.salvar('eventos.jsonl',dict(coleta.contexto,erro=type(err).__name__,parada=coleta.parada))
 finally:
  for e in dbs.values():e.dispose()
 final=dict(envios=dict(coleta.contagens),custo_reportado_estimado_usd=coleta.usd,interrupcao=coleta.parada,atendimentos_encerrados=dict(totais))
 (dest/'coleta.json').write_text(json.dumps(final,indent=2))
 return final

if __name__=='__main__':
 ap=argparse.ArgumentParser()
 ap.add_argument('--api',type=Path);ap.add_argument('--socket')
 a=ap.parse_args()
 if a.api:
  assert a.socket and Path(a.socket).is_dir()
  load_dotenv('.env')
  assert b.configurar_modelos()==b.configurar_modelos(b.MODELOS)
  key=os.getenv('OPENAI_API_KEY') or os.getenv('MAX_OPENAI_API_KEY');assert key
  print(executar(a.api,a.socket,key),flush=True)
 else:print('Pré-validação: 36 atendimentos, 104 turnos, textos e hashes conferidos.')
