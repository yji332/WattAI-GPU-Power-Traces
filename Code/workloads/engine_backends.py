"""Native inference adapters. No manifest, engine substitution or remote downloads."""
from common import local_work_dir,validate_lengths

class Backend:
    def __init__(self,c):
        local_work_dir()
        import torch
        from transformers import AutoTokenizer,AutoModelForCausalLM,GenerationConfig
        self.c=c;self.torch=torch;self.GenerationConfig=GenerationConfig
        if not torch.cuda.is_available():raise RuntimeError('CUDA required')
        torch.manual_seed(c.get('seed',42));torch.cuda.manual_seed_all(c.get('seed',42))
        torch.backends.cuda.matmul.allow_tf32=c['precision']=='tf32';torch.backends.cudnn.allow_tf32=c['precision']=='tf32'
        self.tokenizer=AutoTokenizer.from_pretrained(c['model_dir'],local_files_only=True,use_fast=True)
        if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        dtype={'fp16':torch.float16,'bf16':torch.bfloat16,'fp32':torch.float32,'tf32':torch.float32}.get(c['precision'])
        if dtype is None:raise ValueError('Inference supports fp16/bf16/fp32/tf32')
        self.name=c['engine']
        if self.name=='vllm':
            from vllm import LLM,SamplingParams
            self.SamplingParams=SamplingParams
            kw=dict(model=c['model_dir'],tokenizer=c['model_dir'],dtype={torch.float16:'float16',torch.bfloat16:'bfloat16',torch.float32:'float32'}[dtype],
                    max_model_len=c['max_model_len'],max_num_seqs=c.get('max_batch_size',c.get('batch_size',8)),
                    gpu_memory_utilization=c['memory_utilization'],enable_prefix_caching=c.get('prefix_caching',False),seed=c.get('seed',42),
                    tensor_parallel_size=c.get('tensor_parallel_size',1),pipeline_parallel_size=c.get('pipeline_parallel_size',1))
            if c.get('executor_backend','auto')!='auto':kw['distributed_executor_backend']=c['executor_backend']
            self.model=LLM(**kw)
        else:
            if c.get('tensor_parallel_size',1)!=1 or c.get('pipeline_parallel_size',1)!=1:
                raise ValueError('Native PyTorch/DeepSpeed inference adapter currently uses one GPU; TP/PP is implemented by vLLM')
            self.model=AutoModelForCausalLM.from_pretrained(c['model_dir'],local_files_only=True,torch_dtype=dtype).cuda().eval()
            if self.name=='deepspeed':
                import deepspeed
                self.model=deepspeed.init_inference(self.model,dtype=dtype,tensor_parallel={'tp_size':1},replace_with_kernel_inject=False)
            elif self.name!='pytorch':raise ValueError('Unsupported engine')
        print('ENGINE_BACKEND '+self.name,flush=True)

    def generate(self,rows,length):
        if not rows:return []
        torch=self.torch
        if self.name=='vllm':
            params=self.SamplingParams(temperature=0.,max_tokens=length,min_tokens=length,ignore_eos=True,detokenize=False)
            outputs=self.model.generate([{'prompt_token_ids':ids} for ids in rows],params,use_tqdm=False)
            result=[list(x.outputs[0].token_ids) for x in outputs]
        else:
            if len({len(r) for r in rows})!=1:raise ValueError('Native batch requires equal prompt lengths')
            ids=torch.tensor(rows,dtype=torch.long,device='cuda')
            config=self.GenerationConfig(do_sample=False,num_beams=1,min_new_tokens=length,max_new_tokens=length,
                                         eos_token_id=None,pad_token_id=self.tokenizer.pad_token_id,use_cache=True)
            with torch.inference_mode():out=self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),generation_config=config)
            result=out[:,ids.shape[1]:].detach().cpu().tolist()
        validate_lengths(result,len(rows),length)
        return result
