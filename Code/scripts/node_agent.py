#!/usr/bin/env python3
"""Profile one directly configured workload. Coordinates shared markers, not manifests."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

CODE_ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE_ROOT/'workloads'))
from common import validate_power,remove_staged_data

def stop_process(p,timeout=10):
    if p is None:return
    try:os.killpg(p.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        p.wait(timeout=10)

def cleanup_staged(directory):
    marker=Path(directory)/('staged_'+socket.gethostname())
    if not marker.exists():return
    path=Path(marker.read_text())
    allowed={Path('/tmp').resolve(),Path(os.environ.get('SLURM_TMPDIR','/tmp')).resolve()}
    if path.parent.resolve() not in allowed or not path.name.startswith('gpu_profile_data_'):raise ValueError('Unsafe staged-data cleanup path')
    remove_staged_data(path)

def validate_topology(a,target,cfg):
    world=a.nodes*a.gpus_per_node;name=target.name
    if name=='train_parallel.py':
        if world!=cfg['expected_gpus']:raise ValueError('Sampler GPU count must match expected_gpus')
        if cfg['parallelism']=='data_parallel':
            if a.nodes!=1 or a.launcher!='python':raise ValueError('DataParallel needs launcher=python on one node with all GPUs visible')
        elif world>1 and a.launcher=='python':raise ValueError('DDP/FSDP/ZeRO need torchrun or srun, one worker per GPU')
    elif name=='inference_offline.py':
        if a.launcher!='python' or a.nodes!=1:raise ValueError('Offline inference uses one controller process on one node; use vLLM TP/PP for multiple GPUs')
        expected=cfg.get('tensor_parallel_size',1)*cfg.get('pipeline_parallel_size',1) if cfg.get('engine')=='vllm' else 1
        if world!=expected:raise ValueError(f'Sampler GPUs={world}, but inference engine uses {expected}; match gpus-per-node to TP*PP')
    elif name=='inference_client.py':
        if a.launcher!='python' or a.nodes!=1:raise ValueError('Online client is one controller process on the server node')
        if world!=a.server_gpus:raise ValueError('Sampler GPU count must match --server-gpus; run the server on those allocated GPUs')
    elif name=='train_detection.py':
        if world!=1 or a.launcher!='python':raise ValueError('The detection entry supports one GPU with launcher=python')
    elif a.launcher=='python' and world!=1:
        raise ValueError('A single-process training workload uses one GPU; use torchrun/srun to sample multiple active training GPUs')

def validate_controller_host(a):
    if not os.environ.get('SLURM_JOB_ID'):return
    nodes=os.environ.get('SLURM_JOB_NODELIST') or os.environ.get('SLURM_NODELIST')
    if not nodes:raise RuntimeError('SLURM_JOB_ID is set without a node list; start the wrapper inside the allocated compute-node shell/batch job')
    hosts=subprocess.check_output(['scontrol','show','hostnames',nodes],text=True).splitlines()
    current=socket.gethostname().split('.')[0]
    if current not in {h.split('.')[0] for h in hosts}:
        raise RuntimeError('Profiler controller must run on an allocated compute node, not a login host. Start it through srun or in the sbatch body.')
    if a.nodes>1 and len(hosts)!=a.nodes:raise ValueError('For a multi-node run, --nodes must match the allocation node count so workload and sampler use the same node set')

def command_plan(a,target,workargs,run_dir):
    world=a.nodes*a.gpus_per_node
    node_args=[f'--nodelist={socket.gethostname().split(".")[0]}'] if a.nodes==1 and os.environ.get('SLURM_JOB_ID') else []
    if a.launcher=='python':
        if a.nodes!=1:raise ValueError('python launcher is single-node; use srun for multi-node training')
        work=[a.python,str(target),*workargs];workers=1
    elif a.launcher=='torchrun':
        if a.nodes!=1:raise ValueError('Use srun for the provided multi-node setup')
        work=[a.python,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={a.gpus_per_node}',str(target),*workargs];workers=a.gpus_per_node
    else:
        work=['srun','--overlap',*node_args,f'--nodes={a.nodes}',f'--ntasks={world}',f'--ntasks-per-node={a.gpus_per_node}',
              '--gpus-per-task=1',f'--cpus-per-task={a.cpus_per_task}','--kill-on-bad-exit=1',f'--chdir={CODE_ROOT}',a.python,str(target),*workargs];workers=world
    binary=Path(a.sampler).resolve() if a.sampler else run_dir/'power_sampler'
    sampler=[str(binary),'--output',str(run_dir/'power.partial'),'--stop-file',str(run_dir/'POWER_STOP'),'--interval',str(a.sample_interval),'--expected-ranks',str(world)]
    mode=a.sampler_launcher
    if mode=='auto':mode='srun' if os.environ.get('SLURM_JOB_ID') else ('direct' if world==1 else 'mpirun')
    if mode=='direct' and world!=1:raise ValueError('A direct sampler is one MPI rank; use srun/mpirun for multiple GPUs')
    if mode=='srun':sampler=['srun','--overlap',*node_args,*(['--mpi='+a.mpi_type] if a.mpi_type else []),f'--nodes={a.nodes}',f'--ntasks={world}',f'--ntasks-per-node={a.gpus_per_node}',
                               '--gpus-per-task=1','--cpus-per-task=1','--kill-on-bad-exit=1',f'--chdir={CODE_ROOT}',*sampler]
    elif mode=='mpirun':sampler=['mpirun','-np',str(world),*sampler]
    return work,sampler,workers,world,binary

def wait_condition(test,work,sampler,timeout,description):
    end=time.monotonic()+timeout
    while not test():
        if work is not None and work.poll() is not None:raise RuntimeError(f'Workload exited before {description}: exit={work.returncode}')
        if sampler is not None and sampler.poll() is not None:raise RuntimeError(f'Sampler exited before {description}: exit={sampler.returncode}')
        if time.monotonic()>end:raise TimeoutError(description)
        time.sleep(.1)

def hold(seconds,work,sampler):
    end=time.monotonic()+seconds
    wait_condition(lambda:time.monotonic()>=end,work,sampler,seconds+5,'baseline interval')

def main(argv=None):
    if argv is None and len(sys.argv)==3 and sys.argv[1]=='--cleanup-staged':cleanup_staged(sys.argv[2]);return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload',required=True,help='Filename under workloads/, or an absolute Python path')
    p.add_argument('--root',default=os.environ.get('GPU_PROFILE_ROOT',str(CODE_ROOT)),help='Data/results root; code root stays beside this script')
    p.add_argument('--python',default=os.environ.get('GPU_PROFILE_WORKLOAD_PYTHON',sys.executable))
    p.add_argument('--launcher',choices=['python','torchrun','srun'],default='python')
    p.add_argument('--nodes',type=int,default=1);p.add_argument('--gpus-per-node',type=int,default=1);p.add_argument('--cpus-per-task',type=int,default=8)
    p.add_argument('--server-gpus',type=int,default=1,help='Online client only: GPUs used by the separately launched server on this node')
    p.add_argument('--sampler');p.add_argument('--sampler-launcher',choices=['auto','direct','srun','mpirun'],default='auto')
    p.add_argument('--mpi-type',default='',help='Optional Slurm MPI plugin, for example pmix; match the loaded MPI toolchain')
    p.add_argument('--sample-interval',type=float,default=5.);p.add_argument('--baseline-seconds',type=float,default=10.)
    p.add_argument('--ready-timeout',type=float,default=3600.);p.add_argument('--run-timeout',type=float,default=36000.)
    p.add_argument('--force',action='store_true');p.add_argument('--dry-run',action='store_true')
    p.add_argument('workargs',nargs=argparse.REMAINDER);a=p.parse_args(argv)
    if min(a.nodes,a.gpus_per_node,a.cpus_per_task,a.server_gpus)<=0 or a.sample_interval<=0 or a.baseline_seconds<0:raise ValueError('Invalid profile resources/interval')
    target=Path(a.workload)
    if not target.is_absolute():target=CODE_ROOT/target if target.parts[0]=='workloads' else CODE_ROOT/'workloads'/target
    target=target.resolve()
    if not target.is_file() or target.suffix!='.py':raise FileNotFoundError(target)
    if target.name in {'inference_server.py','prepare_imdb_tokenized.py'}:raise ValueError('Profile a finite training/offline/client workload, not the server/preprocessor')
    args=a.workargs[1:] if a.workargs[:1]==['--'] else a.workargs
    env=os.environ.copy();env['GPU_PROFILE_ROOT']=str(Path(a.root).resolve());env['PYTHONDONTWRITEBYTECODE']='1';env['PYTHONUNBUFFERED']='1'
    # Ignore a caller's old coordination directory while resolving top-of-file CONFIG.
    env.pop('GPU_PROFILE_COORD_DIR',None)
    cfg=json.loads(subprocess.check_output([a.python,str(target),'--print-config',*args],env=env,text=True))
    validate_topology(a,target,cfg)
    exp=cfg['experiment_id'];m=re.fullmatch(r'EXP[-_]?(\d+)',exp,re.I);tag=f'exp{int(m[1]):03}' if m else exp
    root=Path(a.root).resolve();job=os.environ.get('SLURM_JOB_ID','local_'+str(os.getpid()))
    run_id=job;directory=root/'results/status'/f'{tag}_{run_id}'
    if directory.exists():run_id=job+'_'+str(time.time_ns());directory=root/'results/status'/f'{tag}_{run_id}'
    workcmd,samplecmd,workers,ranks,binary=command_plan(a,target,args,directory)
    plan=dict(experiment_id=exp,config=cfg,job_id=job,workload_command=workcmd,sampler_command=samplecmd,
              expected_worker_processes=workers,expected_power_ranks=ranks,coordination_directory=str(directory))
    if a.dry_run:print(json.dumps(plan,indent=2));return
    validate_controller_host(a)
    if a.launcher=='srun' and not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('srun launcher requires an existing allocation; this script does not submit jobs')
    for sub in ['power','output','error','status']:(root/'results'/sub).mkdir(parents=True,exist_ok=True)
    final=root/'results/power'/f'{tag}_power'
    if final.exists() and not a.force:raise FileExistsError(str(final)+' exists; --force keeps a backup before replacing after SUCCESS')
    directory.mkdir();(directory/'config.json').write_text(json.dumps(plan,indent=2))
    if final.exists():shutil.copy2(final,directory/'previous_adopted_power')
    env.update(GPU_PROFILE_COORD_DIR=str(directory),GPU_PROFILE_EXPERIMENT_ID=exp)
    if a.launcher=='python':env['GPU_PROFILE_FORCE_SINGLE']='1'
    else:env.pop('GPU_PROFILE_FORCE_SINGLE',None)
    if a.launcher=='srun':
        for name in ['RANK','WORLD_SIZE','LOCAL_RANK','LOCAL_WORLD_SIZE']:env.pop(name,None)
    if a.launcher=='srun' and ranks>1:
        hosts=subprocess.check_output(['scontrol','show','hostnames',os.environ['SLURM_JOB_NODELIST']],text=True).splitlines()
        env.setdefault('MASTER_ADDR',hosts[0])
        with socket.socket() as probe:probe.bind(('',0));port=probe.getsockname()[1]
        env.setdefault('MASTER_PORT',str(port))
    output=root/'results/output'/f'{tag}_{run_id}_output.txt';error=root/'results/error'/f'{tag}_{run_id}_error.txt'
    work=sampler=None;success=False
    def interrupt(signum,_):raise InterruptedError('Profiler interrupted by signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    try:
        with output.open('w') as out,error.open('w') as err:
            out.write(json.dumps(plan)+'\n');out.flush()
            if not a.sampler:subprocess.run(['bash',str(CODE_ROOT/'scripts/build_power.sh'),str(binary)],env=env,stdout=out,stderr=err,check=True)
            elif not binary.is_file():raise FileNotFoundError(binary)
            work=subprocess.Popen(workcmd,env=env,cwd=CODE_ROOT,stdout=out,stderr=err,start_new_session=True)
            wait_condition(lambda:all((directory/f'READY_{r}').exists() for r in range(workers)),work,None,a.ready_timeout,'all worker READY markers')
            sampler=subprocess.Popen(samplecmd,env=env,cwd=CODE_ROOT,stdout=out,stderr=err,start_new_session=True)
            wait_condition(lambda:any('SAMPLER_START_UNIX' in path.read_text(errors='replace') for path in [error,output]),work,sampler,min(a.ready_timeout,120),'sampler start')
            hold(a.baseline_seconds,work,sampler)
            (directory/'GO').touch()
            wait_condition(lambda:all((directory/f'DONE_{r}').exists() for r in range(workers)),work,sampler,a.run_timeout,'all worker DONE markers')
            hold(a.baseline_seconds,work,sampler);(directory/'POWER_STOP').touch()
            if sampler.wait(timeout=30)!=0:raise RuntimeError('Sampler failed to finalize')
            validation=validate_power(directory/'power.partial',ranks)
            (directory/'STOP').touch()
            if work.wait(timeout=120)!=0:raise RuntimeError('Workload failed during shutdown')
            shutil.copy2(directory/'power.partial',final.with_name(final.name+'.tmp_'+run_id))
            os.replace(final.with_name(final.name+'.tmp_'+run_id),final)
            validation.update(status='SUCCESS',adopted_power=str(final),job_id=job,experiment_id=exp)
            (directory/'status.json').write_text(json.dumps(validation,indent=2));out.write(json.dumps(validation)+'\n');out.flush();success=True
            print('SUCCESS '+str(final))
    finally:
        if not success:
            (directory/'ABORT').touch();(directory/'POWER_STOP').touch()
            stop_process(work)
            if sampler is not None:
                try:sampler.wait(timeout=30)
                except subprocess.TimeoutExpired:stop_process(sampler)
            partial=directory/'power.partial'
            if partial.exists():shutil.copy2(partial,root/'results/power'/f'{tag}_power.partial_{run_id}')
            (directory/'status.json').write_text(json.dumps(dict(status='FAILED',experiment_id=exp,job_id=job),indent=2))
        # Temporary data lives on the worker node, never in the code directory.
        if a.nodes==1:cleanup_staged(directory)
        elif os.environ.get('SLURM_JOB_ID'):
            try:
                subprocess.run(['srun','--overlap',f'--nodes={a.nodes}',f'--ntasks={a.nodes}','--ntasks-per-node=1','--cpus-per-task=1',
                                a.python,str(Path(__file__).resolve()),'--cleanup-staged',str(directory)],env=env,timeout=60,check=True)
            except (subprocess.SubprocessError,OSError) as exc:print('Temporary staging cleanup warning: '+str(exc),file=sys.stderr)
if __name__=='__main__':main()
