"""Paced OpenAI-compatible requests with exact token validation and queue metrics."""
from common import ROOT,load_config
CONFIG=dict(experiment_id='online_example',url='http://127.0.0.1:8000',model_name='experiment-model',
            model_dir=str(ROOT/'models/Llama-3.2-1B'),requests=1000,qps=8.,concurrency=16,
            prompt_tokens=256,output_tokens=128,warmup_requests=1,timeout=600.,seed=42)

def validate_response(response,prompt,output):
    response.raise_for_status();data=response.json();usage=data.get('usage',{})
    if len(data.get('choices',[]))!=1 or usage.get('prompt_tokens')!=prompt or usage.get('completion_tokens')!=output:
        raise RuntimeError('Response prompt/output token count does not match the requested workload')

async def requests(c,ids):
    import asyncio,time,statistics,httpx
    semaphore=asyncio.Semaphore(c['concurrency']);lat=[];queue=[];end_to_end=[];errors=[]
    def payload(n):return dict(model=c['model_name'],prompt=ids,max_tokens=n,min_tokens=n,temperature=0.,ignore_eos=True)
    async with httpx.AsyncClient(timeout=c['timeout'],trust_env=False,limits=httpx.Limits(max_connections=c['concurrency'],max_keepalive_connections=c['concurrency'])) as client:
        for _ in range(c['warmup_requests']):
            n=min(8,c['output_tokens']);r=await client.post(c['url']+'/v1/completions',json=payload(n));validate_response(r,len(ids),n)
        from common import begin,finish
        ctx=dict(rank=0,world=1,device=None);begin(c,ctx);start=time.perf_counter()
        async def send(i):
            scheduled=start+i/c['qps'];await asyncio.sleep(max(0.,scheduled-time.perf_counter()));queued=time.perf_counter()
            async with semaphore:
                sent=time.perf_counter()
                try:
                    response=await client.post(c['url']+'/v1/completions',json=payload(c['output_tokens']));validate_response(response,len(ids),c['output_tokens'])
                    end=time.perf_counter();lat.append(end-sent);queue.append(sent-queued);end_to_end.append(end-scheduled)
                except Exception as error:errors.append(type(error).__name__+': '+str(error))
        await asyncio.gather(*(send(i) for i in range(c['requests'])));duration=time.perf_counter()-start
    result=dict(requests_target=c['requests'],success=len(lat),errors=len(errors),generated_tokens=len(lat)*c['output_tokens'],
                duration_s=duration,target_qps=c['qps'],achieved_qps=len(lat)/duration,
                latency_mean_s=statistics.mean(lat) if lat else None,queue_wait_mean_s=statistics.mean(queue) if queue else None,
                end_to_end_mean_s=statistics.mean(end_to_end) if end_to_end else None,sample_errors=errors[:5])
    if errors or len(lat)!=c['requests']:raise RuntimeError(str(result))
    if duration<(c['requests']-1)/c['qps']-.01:raise RuntimeError('Request pacing interval not completed')
    finish(c,ctx,result);return result

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir
    local_work_dir()
    import asyncio
    from common import local_work_dir,prompt_ids
    local_work_dir()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(c['model_dir'],local_files_only=True,use_fast=True)
    asyncio.run(requests(c,prompt_ids(tokenizer,c['prompt_tokens'])))
if __name__=='__main__':main()
