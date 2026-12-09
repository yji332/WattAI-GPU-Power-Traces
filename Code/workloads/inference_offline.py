"""Fixed-token offline generation with PyTorch, vLLM or DeepSpeed."""
from common import ROOT,load_config
CONFIG=dict(experiment_id='offline_example',model_dir=str(ROOT/'models/Llama-3.2-1B'),engine='vllm',precision='fp16',
            batch_size=4,prompt_tokens=256,output_tokens=128,requests=1000,max_model_len=512,
            tensor_parallel_size=1,pipeline_parallel_size=1,executor_backend='auto',memory_utilization=.85,
            prefix_caching=False,warmup_requests=2,seed=42,log_every=100)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir
    local_work_dir()
    import time
    from common import prompt_ids,begin,finish
    from engine_backends import Backend
    backend=Backend(c);ids=prompt_ids(backend.tokenizer,c['prompt_tokens'])
    if c['warmup_requests']>0:backend.generate([ids]*min(c['batch_size'],c['warmup_requests']),min(8,c['output_tokens']))
    ctx=dict(rank=0,world=1,device=backend.torch.device('cuda:0'))
    begin(c,ctx);completed=tokens=0;start=time.monotonic()
    while completed<c['requests']:
        size=min(c['batch_size'],c['requests']-completed);rows=backend.generate([ids]*size,c['output_tokens'])
        completed+=len(rows);tokens+=sum(len(x) for x in rows)
        if completed%c['log_every']==0:print(f'REQUESTS {completed}/{c["requests"]}',flush=True)
    duration=time.monotonic()-start
    if completed!=c['requests'] or tokens!=c['requests']*c['output_tokens']:raise RuntimeError('Incomplete request/token target')
    finish(c,ctx,dict(success=completed,errors=0,generated_tokens=tokens,duration_s=duration,requests_per_s=completed/duration))
if __name__=='__main__':main()
