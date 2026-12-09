"""Explicit DP/DDP/FSDP/ZeRO comparison. batch_size is the effective global batch."""
from common import ROOT,load_config
CONFIG=dict(stage_data=False,experiment_id='parallel_example',data_dir=str(ROOT/'datasets/WikiText103'),model_dir=str(ROOT/'models/Llama-3.2-1B'),
            objective='clm',model_variant='local_config',parallelism='ddp',expected_gpus=4,sequence_length=512,
            batch_size=16,batch_scope='global',grad_accum=1,precision='bf16',optimizer='adamw',lr=.0003,weight_decay=.01,
            momentum=0.,stop_rule='updates',updates=500,epochs=1,scheduler_step='update',gradient_checkpointing=False,
            use_cache=False,num_workers=2,seed=42,drop_last=True,log_every=25)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    if c['stop_rule']!='updates' or c['grad_accum']!=1 or c['batch_scope']!='global':raise ValueError('Parallel comparison requires fixed optimizer updates, global batch_size and grad_accum=1')
    import torch
    from common import setup_device,amp_context,prepare_model,enable_checkpointing,make_optimizer,train,begin,finish,close_distributed,batch_sizes
    from pretrain_lm import build_lm,lm_loader
    dp=c['parallelism']=='data_parallel';ctx=setup_device(c,distributed=not dp)
    try:
        gpus=torch.cuda.device_count() if dp else ctx['world']
        if gpus!=c['expected_gpus']:raise ValueError(f'Expected {c["expected_gpus"]} GPUs, found {gpus}')
        if c['parallelism'] in {'fsdp','zero3'} and ctx['world']<2:raise ValueError('FSDP/ZeRO comparison requires a distributed launch with at least two workers')
        if dp and c['batch_size']%gpus:raise ValueError('DataParallel needs equal per-device batches for scalar loss averaging')
        spec=None
        if c['parallelism']=='zero3':
            if c['precision']=='fp64':raise ValueError('ZeRO-3 entry supports fp32/tf32/fp16/bf16, not fp64')
            import deepspeed
            micro,effective=batch_sizes(c,ctx['world'])
            spec=dict(train_batch_size=effective,train_micro_batch_size_per_gpu=micro,gradient_accumulation_steps=1,
                      bf16=dict(enabled=c['precision']=='bf16'),fp16=dict(enabled=c['precision']=='fp16'),
                      zero_optimization=dict(stage=3,overlap_comm=True,contiguous_gradients=True),zero_allow_untested_optimizer=True)
            # Partition parameters during construction rather than materializing a full GPU replica.
            with deepspeed.zero.Init(config_dict_or_path=spec):
                tok,inner=build_lm(c,ctx)
            enable_checkpointing(inner,c)
        else:
            tok,inner=build_lm(c,ctx)
            # FSDP receives CPU parameters and moves/shards each wrapped unit itself.
            inner=prepare_model(inner,c,ctx,ddp=False,move_to_device=c['parallelism']!='fsdp')
        class LossOnly(torch.nn.Module):
            def __init__(self,model):super().__init__();self.model=model
            def forward(self,**batch):
                # Autocast must also execute inside DataParallel worker threads.
                with amp_context(c):return self.model(**batch).loss
        model=LossOnly(inner)
        if dp:model=torch.nn.DataParallel(model,device_ids=list(range(gpus)))
        elif c['parallelism']=='ddp' and ctx['world']>1:model=torch.nn.parallel.DistributedDataParallel(model,device_ids=[ctx['local']],broadcast_buffers=False)
        elif c['parallelism']=='fsdp':
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,MixedPrecision,ShardingStrategy
            from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
            import functools
            layer_types={type(m) for m in model.modules() if type(m).__name__ in {'LlamaDecoderLayer','GPT2Block','BertLayer'}}
            if not layer_types:raise ValueError('No supported transformer layers found for FSDP auto-wrap')
            dtype={'bf16':torch.bfloat16,'fp16':torch.float16,'fp64':torch.float64}.get(c['precision'],torch.float32)
            model=FSDP(model,auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=layer_types),
                       mixed_precision=MixedPrecision(param_dtype=dtype,reduce_dtype=dtype,buffer_dtype=dtype),
                       sharding_strategy=ShardingStrategy.FULL_SHARD,device_id=ctx['local'],use_orig_params=True)
        loader=lm_loader(c,ctx,tok);opt=make_optimizer(model,c);engine=None
        if c['parallelism']=='zero3':
            engine,opt,_,_=deepspeed.initialize(model=model,optimizer=opt,config=spec,dist_init_required=False);model=engine
        begin(c,ctx);result=train(model,loader,opt,c,ctx,lambda b:model(**b).mean(),engine=engine)
        result['effective_global_batch']=c['batch_size'];result['gpu_count']=gpus;finish(c,ctx,result)
    finally:close_distributed()
if __name__=='__main__':main()
