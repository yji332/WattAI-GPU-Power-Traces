"""Local inference service. Start this first; profile inference_client.py requests."""
from common import ROOT,load_config
CONFIG=dict(experiment_id='server_example',model_dir=str(ROOT/'models/Llama-3.2-1B'),model_name='experiment-model',
            engine='vllm',precision='fp16',host='127.0.0.1',port=8000,max_model_len=512,max_batch_size=8,
            dynamic_batching=True,batch_wait_s=.02,request_timeout=600.,memory_utilization=.85,
            tensor_parallel_size=1,pipeline_parallel_size=1,executor_backend='auto',prefix_caching=False,seed=42)

def native_server(c,backend):
    import json,queue,threading,time
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    pending=queue.Queue();closing=threading.Event()
    def worker():
        carry=None
        while not closing.is_set():
            try:first=carry if carry is not None else pending.get(timeout=.2)
            except queue.Empty:continue
            carry=None;batch=[first];deadline=time.monotonic()+c['batch_wait_s']
            if c['dynamic_batching']:
                while len(batch)<c['max_batch_size'] and time.monotonic()<deadline:
                    try:item=pending.get(timeout=max(.0001,deadline-time.monotonic()))
                    except queue.Empty:break
                    if (len(item['ids']),item['length'])!=(len(first['ids']),first['length']):carry=item;break
                    batch.append(item)
            try:
                outputs=backend.generate([r['ids'] for r in batch],first['length'])
                for r,ids in zip(batch,outputs):r['output']=ids
            except Exception as exc:
                for r in batch:r['error']=f'{type(exc).__name__}: {exc}'
            finally:
                for r in batch:r['event'].set()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def send_json(self,status,obj):
            raw=json.dumps(obj).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)
        def do_GET(self):self.send_json(200,{'status':'ok'}) if self.path=='/health' else self.send_json(404,{'error':'not found'})
        def do_POST(self):
            if self.path!='/v1/completions':self.send_json(404,{'error':'not found'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=4*1024*1024:raise ValueError('Invalid payload size')
                payload=json.loads(self.rfile.read(size));ids=payload['prompt'];length=int(payload['max_tokens'])
                if payload.get('model')!=c['model_name']:raise ValueError('Wrong served model name')
                if isinstance(ids,str):ids=backend.tokenizer.encode(ids,add_special_tokens=False)
                if not isinstance(ids,list) or not ids or any(not isinstance(x,int) or x<0 for x in ids):raise ValueError('Prompt must contain token IDs')
                if length<=0 or int(payload.get('min_tokens',length))!=length or len(ids)+length>c['max_model_len']:raise ValueError('Invalid fixed generation/context length')
                if payload.get('temperature',0.)!=0.:raise ValueError('Representative server uses deterministic generation')
            except Exception as exc:self.send_json(400,{'error':str(exc)});return
            item=dict(ids=ids,length=length,event=threading.Event());pending.put(item)
            if not item['event'].wait(c['request_timeout']):self.send_json(504,{'error':'Generation timeout'});return
            if 'error' in item:self.send_json(500,{'error':item['error']});return
            out=item['output'];self.send_json(200,dict(model=c['model_name'],choices=[dict(index=0,text=backend.tokenizer.decode(out),finish_reason='length')],usage=dict(prompt_tokens=len(ids),completion_tokens=len(out),total_tokens=len(ids)+len(out))))
    server=ThreadingHTTPServer((c['host'],c['port']),Handler);server.daemon_threads=True
    thread=threading.Thread(target=worker,daemon=True);thread.start()
    print('ENGINE_READY '+json.dumps(c),flush=True)
    try:server.serve_forever(poll_interval=.2)
    finally:closing.set();server.server_close();thread.join(timeout=5)

def run_server_process(command,shutdown_timeout=90.):
    """Keep a parent process to forward signals and clean up its local caches."""
    import os,signal,subprocess,time
    process=subprocess.Popen(command,start_new_session=True);deadline=None;interrupted=False
    old_handlers={}
    def forward(signum,_):
        nonlocal deadline,interrupted
        interrupted=True
        if deadline is None:deadline=time.monotonic()+shutdown_timeout
        try:os.killpg(process.pid,signum)
        except ProcessLookupError:pass
    try:
        for signum in [signal.SIGTERM,signal.SIGINT]:
            old_handlers[signum]=signal.getsignal(signum);signal.signal(signum,forward)
        while process.poll() is None:
            if deadline is not None and time.monotonic()>=deadline:
                try:os.killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                break
            time.sleep(.1)
        code=process.wait()
        if code and not interrupted:raise subprocess.CalledProcessError(code,command)
    finally:
        # Also stop surviving descendants if the server's root process exited early.
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        if process.poll() is None:
            try:process.wait(timeout=shutdown_timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        for signum,handler in old_handlers.items():signal.signal(signum,handler)


def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir
    local_work_dir()
    import os,subprocess,sys,signal
    from common import local_work_dir
    if os.environ.get('GPU_PROFILE_COORD_DIR'):raise ValueError('Start the server separately; run_workload.sh should wrap inference_client.py, not a never-ending server')
    local_work_dir()
    if c['engine']=='vllm':
        dtype={'fp16':'float16','bf16':'bfloat16','fp32':'float32'}.get(c['precision'])
        if dtype is None:raise ValueError('vLLM server precision must be fp16/bf16/fp32')
        cmd=[sys.executable,'-m','vllm.entrypoints.openai.api_server','--model',c['model_dir'],'--served-model-name',c['model_name'],
             '--host',c['host'],'--port',str(c['port']),'--dtype',dtype,'--max-model-len',str(c['max_model_len']),
             '--max-num-seqs',str(c['max_batch_size'] if c['dynamic_batching'] else 1),'--gpu-memory-utilization',str(c['memory_utilization']),
             '--tensor-parallel-size',str(c['tensor_parallel_size']),'--pipeline-parallel-size',str(c['pipeline_parallel_size']),
             '--enable-prefix-caching' if c['prefix_caching'] else '--no-enable-prefix-caching','--seed',str(c['seed'])]
        if c['executor_backend']!='auto':cmd+=['--distributed-executor-backend',c['executor_backend']]
        # Retain this parent so atexit removes its temporary cache directory.
        run_server_process(cmd);return
    from engine_backends import Backend
    native_server(c,Backend(c))
if __name__=='__main__':main()
