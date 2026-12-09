"""Pretrained BERT/LLaMA sequence classification with explicit input/schedule choices."""
from common import ROOT,load_config

CONFIG=dict(stage_data=False,experiment_id='finetune_example',data_dir=str(ROOT/'datasets/IMDB/aclImdb'),model_dir=str(ROOT/'models/bert-base-uncased'),
            input_format='raw',split_order='negative_first',sequence_length=512,train_fraction=.8,use_validation=True,
            batch_size=16,batch_scope='global',grad_accum=1,precision='bf16',optimizer='adamw',lr=.00002,weight_decay=.01,
            momentum=0.,stop_rule='epochs',epochs=3,updates=500,scheduler_step='epoch',gradient_checkpointing=False,
            num_workers=4,seed=42,drop_last=False,log_every=25)

def datasets_for(c,tok):
    from pathlib import Path
    import torch
    from torch.utils.data import Dataset,ConcatDataset
    root=Path(c['data_dir'])
    class Cached(Dataset):
        def __init__(self,path):
            self.data=torch.load(path,map_location='cpu',weights_only=True)
            if not isinstance(self.data,dict) or not {'input_ids','attention_mask','labels'}<=self.data.keys():raise ValueError('Expected pretokenized tensor dict')
            self.n=len(self.data['labels'])
            x=self.data['input_ids'];mask=self.data['attention_mask'];labels=self.data['labels']
            if x.ndim!=2 or x.shape[1]!=c['sequence_length']:raise ValueError('Cache length disagrees with sequence_length')
            if mask.shape!=x.shape or labels.ndim!=1 or len(x)!=self.n:raise ValueError('Inconsistent cache tensor shapes')
        def __len__(self):return self.n
        def __getitem__(self,i):return {k:v[i] for k,v in self.data.items()}
    if c['input_format']=='tokenized':
        import json
        from common import tokenizer_fingerprint
        provenance=root/'preprocessing.json'
        if not provenance.is_file():raise ValueError('Cache provenance missing: rebuild with prepare_imdb_tokenized.py to create preprocessing.json')
        meta=json.loads(provenance.read_text());saved=meta.get('config',{})
        if meta.get('tokenizer_fingerprint')!=tokenizer_fingerprint(tok):raise ValueError('Cache tokenizer does not match the configured model/tokenizer; rebuild the cache')
        keys=['seed','split_order','sequence_length']+(['train_fraction'] if c['use_validation'] else [])
        for key in keys:
            if saved.get(key)!=c[key]:raise ValueError(f'Cache {key}={saved.get(key)!r} differs from requested {c[key]!r}; rebuild cache or match CONFIG')
        tr,va,te=Cached(root/'train.pt'),Cached(root/'validation.pt'),Cached(root/'test.pt')
        for key,ds in [('train',tr),('validation',va),('test',te)]:
            if meta.get('split_sizes',{}).get(key)!=len(ds):raise ValueError('Cache split size disagrees with preprocessing.json')
        c['cache_tokenizer_fingerprint']=meta['tokenizer_fingerprint']
        c['effective_train_fraction']=c['train_fraction'] if c['use_validation'] else 1.
        return (tr,va,te) if c['use_validation'] else (ConcatDataset([tr,va]),None,te)
    if c['input_format']!='raw':raise ValueError('input_format must be raw/tokenized')
    if (root/'aclImdb').is_dir():root=root/'aclImdb'
    order=[(0,'neg'),(1,'pos')] if c['split_order']=='negative_first' else [(1,'pos'),(0,'neg')]
    if c['split_order'] not in {'negative_first','positive_first'}:raise ValueError('Unknown split_order')
    def read(split):
        result=[]
        for label,sub in order:
            for p in sorted((root/split/sub).glob('*.txt')):result.append((p.read_text(encoding='utf-8',errors='replace'),label))
        if not result:raise FileNotFoundError(root/split)
        return result
    class Reviews(Dataset):
        def __init__(self,rows):self.rows=rows
        def __len__(self):return len(self.rows)
        def __getitem__(self,i):
            text,label=self.rows[i];x=tok(text,truncation=True,max_length=c['sequence_length'],padding='max_length',return_tensors='pt')
            return dict(input_ids=x['input_ids'][0],attention_mask=x['attention_mask'][0],labels=torch.tensor(label,dtype=torch.long))
    rows=read('train');ids=torch.randperm(len(rows),generator=torch.Generator().manual_seed(c['seed'])).tolist()
    cut=int(len(ids)*c['train_fraction']) if c['use_validation'] else len(ids)
    return Reviews([rows[i] for i in ids[:cut]]),Reviews([rows[i] for i in ids[cut:]]) if c['use_validation'] else None,Reviews(read('test'))

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    if not 0<c['train_fraction']<1:raise ValueError('train_fraction must be between 0 and 1')
    from common import setup_device,make_loader,prepare_model,make_optimizer,train,evaluate_classifier,begin,finish,close_distributed
    from transformers import AutoTokenizer,AutoConfig,AutoModelForSequenceClassification
    ctx=setup_device(c)
    try:
        tok=AutoTokenizer.from_pretrained(c['model_dir'],local_files_only=True,use_fast=True)
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        spec=AutoConfig.from_pretrained(c['model_dir'],local_files_only=True);maximum=getattr(spec,'max_position_embeddings',0)
        if maximum and c['sequence_length']>maximum:raise ValueError('sequence_length exceeds existing positional embeddings')
        tr,va,te=datasets_for(c,tok);loader=make_loader(tr,c,ctx)
        vl=make_loader(va,c,ctx,False) if va is not None else None;tl=make_loader(te,c,ctx,False)
        model=AutoModelForSequenceClassification.from_pretrained(c['model_dir'],local_files_only=True,num_labels=2)
        model.config.pad_token_id=tok.pad_token_id;model.config.use_cache=False;model=prepare_model(model,c,ctx);opt=make_optimizer(model,c)
        callback=(lambda:evaluate_classifier(model,vl,c,ctx)) if vl is not None else None
        begin(c,ctx);result=train(model,loader,opt,c,ctx,lambda b:model(**b).loss,callback)
        result['test']=evaluate_classifier(model,tl,c,ctx);finish(c,ctx,result)
    finally:close_distributed()
if __name__=='__main__':main()
