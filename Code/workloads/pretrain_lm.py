"""Local-config random-initialized MLM/CLM; labels are shifted by the model only."""
from common import ROOT,load_config

CONFIG=dict(stage_data=False,experiment_id='pretrain_example',data_dir=str(ROOT/'datasets/WikiText103'),model_dir=str(ROOT/'models/bert-base-uncased'),
            objective='mlm',model_variant='local_config',sequence_length=512,batch_size=16,batch_scope='global',grad_accum=1,
            precision='bf16',optimizer='adamw',lr=.0003,weight_decay=.01,momentum=0.,stop_rule='updates',updates=500,epochs=1,
            scheduler_step='update',gradient_checkpointing=False,use_cache=False,num_workers=2,seed=42,drop_last=True,log_every=25)

def build_lm(c,ctx):
    from transformers import AutoTokenizer,AutoConfig,AutoModelForMaskedLM,AutoModelForCausalLM,BertConfig,GPT2Config
    from common import prepare_model
    tok=AutoTokenizer.from_pretrained(c['model_dir'],local_files_only=True,use_fast=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    if c['model_variant']=='bert_large':
        cfg=BertConfig(vocab_size=len(tok),hidden_size=1024,num_hidden_layers=24,num_attention_heads=16,intermediate_size=4096,max_position_embeddings=512)
    elif c['model_variant']=='gpt2_small':
        cfg=GPT2Config(vocab_size=len(tok),n_positions=1024,n_ctx=1024,n_embd=768,n_layer=12,n_head=12,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id)
    elif c['model_variant']=='local_config':cfg=AutoConfig.from_pretrained(c['model_dir'],local_files_only=True)
    else:raise ValueError('model_variant must be local_config/bert_large/gpt2_small')
    maximum=getattr(cfg,'max_position_embeddings',getattr(cfg,'n_positions',0))
    if maximum and c['sequence_length']>maximum:raise ValueError('Requested sequence length exceeds the existing model context; embeddings are not silently resized')
    cfg.use_cache=c['use_cache'];cls=AutoModelForMaskedLM if c['objective']=='mlm' else AutoModelForCausalLM
    model=cls.from_config(cfg)
    return tok,model

def lm_loader(c,ctx,tok):
    from transformers import DataCollatorForLanguageModeling
    from common import find_wikitext,wiki_dataset,make_loader,causal_collate
    ds=wiki_dataset(find_wikitext(c['data_dir']),tok,c,ctx)
    collate=DataCollatorForLanguageModeling(tok,mlm=True,mlm_probability=.15) if c['objective']=='mlm' else causal_collate
    return make_loader(ds,c,ctx,True,collate)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    if c['stop_rule']!='updates':raise ValueError('Streaming pretraining uses stop_rule=updates; epochs are not an interchangeable stop target')
    from common import setup_device,prepare_model,make_optimizer,train,begin,finish,close_distributed,batch_sizes
    ctx=setup_device(c)
    try:
        tok,model=build_lm(c,ctx);model=prepare_model(model,c,ctx);loader=lm_loader(c,ctx,tok);opt=make_optimizer(model,c)
        begin(c,ctx);result=train(model,loader,opt,c,ctx,lambda b:model(**b).loss)
        result.update(initialization='random local config',label_shift='model_internal_only',effective_global_batch=batch_sizes(c,ctx['world'])[1]);finish(c,ctx,result)
    finally:close_distributed()
if __name__=='__main__':main()
