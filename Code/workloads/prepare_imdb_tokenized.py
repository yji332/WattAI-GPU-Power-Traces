"""Prepare reproducible local tensor caches; no GPU or manifest needed."""
from common import ROOT,load_config
CONFIG=dict(data_dir=str(ROOT/'datasets/IMDB/aclImdb'),model_dir=str(ROOT/'models/bert-base-uncased'),
            output_dir=str(ROOT/'datasets/IMDB_tokenized_512'),sequence_length=512,split_order='positive_first',
            train_fraction=.8,seed=42,overwrite=False)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,tokenizer_fingerprint
    local_work_dir()
    import json,torch
    from pathlib import Path
    from transformers import AutoTokenizer
    from common import local_work_dir
    local_work_dir();root=Path(c['data_dir']);out=Path(c['output_dir'])
    if (root/'aclImdb').is_dir():root=root/'aclImdb'
    files=[out/f'{name}.pt' for name in ['train','validation','test']]
    if any(p.exists() for p in files) and not c['overwrite']:raise FileExistsError('Cache exists; use --overwrite explicitly')
    if c['split_order'] not in {'positive_first','negative_first'}:raise ValueError('Unknown split_order')
    if not 0<c['train_fraction']<1:raise ValueError('train_fraction must be between 0 and 1')
    order=[(1,'pos'),(0,'neg')] if c['split_order']=='positive_first' else [(0,'neg'),(1,'pos')]
    def read(split):
        rows=[]
        for label,folder in order:
            for path in sorted((root/split/folder).glob('*.txt')):rows.append((path.read_text(encoding='utf-8',errors='replace'),label))
        if not rows:raise FileNotFoundError(root/split)
        return rows
    train=read('train');ids=torch.randperm(len(train),generator=torch.Generator().manual_seed(c['seed'])).tolist();cut=int(len(ids)*c['train_fraction'])
    splits={'train':[train[i] for i in ids[:cut]],'validation':[train[i] for i in ids[cut:]],'test':read('test')}
    tok=AutoTokenizer.from_pretrained(c['model_dir'],local_files_only=True,use_fast=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    fingerprint=tokenizer_fingerprint(tok)
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in splits.items():
        encoded=tok([x[0] for x in rows],padding='max_length',truncation=True,max_length=c['sequence_length'],return_tensors='pt')
        obj=dict(input_ids=encoded['input_ids'],attention_mask=encoded['attention_mask'],labels=torch.tensor([x[1] for x in rows],dtype=torch.long))
        torch.save(obj,out/f'{name}.pt')
    (out/'preprocessing.json').write_text(json.dumps(dict(schema_version=1,tokenizer_fingerprint=fingerprint,config=c,split_sizes={k:len(v) for k,v in splits.items()}),indent=2))
    print('STATUS: SUCCESS')
if __name__=='__main__':main()
