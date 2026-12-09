"""Shared configuration, device setup, training and profiling contracts.

No manifest is read. GPU libraries are imported only when a workload runs.
"""
import argparse
import atexit
import contextlib
from collections.abc import Mapping
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import tempfile
import time

ROOT = Path(os.environ.get('GPU_PROFILE_ROOT', Path(__file__).resolve().parents[1]))
_LOCAL = None


def load_config(defaults, description=None, argv=None):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    values = dict(defaults)
    if 'experiment_id' in values:
        values['experiment_id'] = os.environ.get('GPU_PROFILE_EXPERIMENT_ID', values['experiment_id'])
    for key, value in values.items():
        flags = ['--' + key.replace('_', '-')]
        if key == 'lr': flags.append('--learning-rate')
        if key == 'updates': flags.append('--steps')
        options = dict(dest=key, default=value, help=key.replace('_', ' '))
        if isinstance(value, bool): options['action'] = argparse.BooleanOptionalAction
        else: options['type'] = type(value) if value is not None else str
        parser.add_argument(*flags, **options)
    parser.add_argument('--print-config', action='store_true', help='Print resolved settings without loading GPU libraries')
    args = vars(parser.parse_args(argv)); print_only = args.pop('print_config')
    for key in ['precision', 'stop_rule', 'batch_scope', 'scheduler_step', 'optimizer', 'objective', 'parallelism', 'engine']:
        if key in args: args[key] = str(args[key]).lower()
    for key in ['data_dir', 'model_dir', 'output_dir']:
        if args.get(key):
            path = Path(args[key]).expanduser()
            args[key] = str(path if path.is_absolute() else ROOT / path)
    validate_config(args)
    if print_only:
        print(json.dumps(args, sort_keys=True)); raise SystemExit(0)
    expected = os.environ.get('GPU_PROFILE_EXPERIMENT_ID')
    if expected and args.get('experiment_id') != expected:
        raise ValueError('Workload experiment_id disagrees with profiler experiment_id')
    return args


def validate_config(c):
    for key in ['batch_size', 'grad_accum', 'epochs', 'updates', 'sequence_length', 'prompt_tokens', 'output_tokens', 'requests', 'concurrency', 'tensor_parallel_size', 'pipeline_parallel_size', 'max_batch_size']:
        if key in c and int(c[key]) <= 0: raise ValueError(key + ' must be positive')
    if 'num_workers' in c and c['num_workers'] < 0: raise ValueError('num_workers must be nonnegative')
    if 'qps' in c and c['qps'] <= 0: raise ValueError('qps must be positive')
    if 'lr' in c and c['lr'] <= 0: raise ValueError('lr must be positive')
    allowed = {'precision': {'fp64', 'fp32', 'tf32', 'fp16', 'bf16'}, 'stop_rule': {'epochs', 'updates'},
               'batch_scope': {'global', 'per_gpu'}, 'scheduler_step': {'epoch', 'update'},
               'objective': {'mlm', 'clm'}, 'optimizer': {'sgd', 'adam', 'adamw', 'rmsprop', 'adafactor'},
               'engine': {'pytorch', 'vllm', 'deepspeed'}, 'parallelism': {'data_parallel', 'ddp', 'fsdp', 'zero3'}}
    for key, choices in allowed.items():
        if key in c and c[key] not in choices: raise ValueError(f'{key}: choose from {sorted(choices)}')
    if 'experiment_id' in c:
        e = c['experiment_id']
        if not e or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for ch in e):
            raise ValueError('experiment_id must contain only letters, digits, - and _')
    if c.get('max_model_len') and c.get('prompt_tokens', 0) + c.get('output_tokens', 0) > c['max_model_len']:
        raise ValueError('prompt_tokens + output_tokens exceeds max_model_len')


def local_work_dir():
    global _LOCAL
    if _LOCAL is None:
        base = Path(os.environ.get('SLURM_TMPDIR', '/tmp'))
        base.mkdir(parents=True, exist_ok=True)
        _LOCAL = Path(tempfile.mkdtemp(prefix='gpu_profile_', dir=base))
        atexit.register(shutil.rmtree, _LOCAL, ignore_errors=True)
        for name, child in [('HF_HOME', 'hf'), ('TORCH_HOME', 'torch'), ('XDG_CACHE_HOME', 'cache'),
                            ('TRITON_CACHE_DIR', 'triton'), ('TORCH_EXTENSIONS_DIR', 'extensions'),
                            ('CUDA_CACHE_PATH', 'cuda'), ('VLLM_CACHE_ROOT', 'vllm')]:
            os.environ.setdefault(name, str(_LOCAL / child))
        os.environ.setdefault('HF_HUB_OFFLINE', '1'); os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
        os.environ.setdefault('VLLM_NO_USAGE_STATS', '1')
    return _LOCAL


def batch_sizes(c, world):
    accum = int(c.get('grad_accum', 1)); size = int(c['batch_size'])
    if c.get('batch_scope', 'global') == 'global':
        divisor = world * accum
        if size % divisor: raise ValueError('Global batch_size must be divisible by world_size * grad_accum')
        return size // divisor, size
    return size, size * world * accum


def remove_staged_data(shared):
    shared=Path(shared)
    if shared.exists():
        for path in [shared,*shared.rglob('*')]:
            if not path.is_symlink():path.chmod(path.stat().st_mode|(0o700 if path.is_dir() else 0o600))
        shutil.rmtree(shared)
    for suffix in ['.lock','.ready','.failed']:
        path=Path(str(shared)+suffix)
        if path.is_dir():path.rmdir()
        else:path.unlink(missing_ok=True)


def prepare_data(c):
    """Optional per-node copy, performed before READY and before sampling."""
    if not c.get('stage_data',False):return
    import socket
    source=Path(c['data_dir']);base=os.environ.get('SLURM_TMPDIR','/tmp')
    token=os.environ.get('GPU_PROFILE_COORD_DIR') or str(os.getpid())
    key=hashlib.sha256((str(source.resolve())+token).encode()).hexdigest()[:20]
    shared=Path(base)/('gpu_profile_data_'+key);lock=Path(str(shared)+'.lock');ready=Path(str(shared)+'.ready')
    try:lock.mkdir();owner=True
    except FileExistsError:owner=False
    if owner:
        coord=os.environ.get('GPU_PROFILE_COORD_DIR')
        if coord:Path(coord,'staged_'+socket.gethostname()).write_text(str(shared))
        else:atexit.register(remove_staged_data,shared)
        try:
            if shared.exists():shutil.rmtree(shared)
            if source.is_file():shared.mkdir();shutil.copy2(source,shared/source.name)
            else:shutil.copytree(source,shared,symlinks=False)
            for path in [shared,*shared.rglob('*')]:
                if not path.is_symlink():path.chmod(path.stat().st_mode|(0o700 if path.is_dir() else 0o600))
            ready.touch()
        except BaseException:
            Path(str(shared)+'.failed').touch();raise
    else:
        end=time.monotonic()+7200
        while not ready.exists():
            if Path(str(shared)+'.failed').exists():raise RuntimeError('Another worker failed to stage data')
            if time.monotonic()>end:raise TimeoutError('Node-local data staging')
            time.sleep(.2)
    c['source_data_dir']=str(source);c['data_dir']=str(shared/source.name if source.is_file() else shared)


def setup_device(c, distributed=True):
    local_work_dir()
    import torch
    import torch.distributed as dist
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required; --print-config/--help work on CPU')
    if os.environ.get('GPU_PROFILE_FORCE_SINGLE')=='1':distributed=False
    if distributed and 'RANK' in os.environ:
        rank, world, local = (int(os.environ.get(k, d)) for k, d in [('RANK', '0'), ('WORLD_SIZE', '1'), ('LOCAL_RANK', '0')])
    elif distributed and 'SLURM_PROCID' in os.environ:
        rank = int(os.environ['SLURM_PROCID']); world = int(os.environ.get('SLURM_NTASKS', '1')); local = int(os.environ.get('SLURM_LOCALID', '0'))
    else: rank, world, local = 0, 1, 0
    device_index = 0 if torch.cuda.device_count() == 1 else local
    if device_index >= torch.cuda.device_count(): raise RuntimeError('Local rank cannot be mapped to a visible CUDA GPU')
    torch.cuda.set_device(device_index)
    if world > 1:
        os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(device_index))
        dist.init_process_group('nccl', init_method='env://')
    random.seed(c.get('seed', 42)); torch.manual_seed(c.get('seed', 42)); torch.cuda.manual_seed_all(c.get('seed', 42))
    try:
        import numpy as np
        np.random.seed(c.get('seed', 42))
    except ImportError: pass
    tf32 = c.get('precision') == 'tf32'
    torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    if c.get('precision') == 'bf16' and not torch.cuda.is_bf16_supported(): raise RuntimeError('BF16 unsupported on this GPU')
    return dict(rank=rank, world=world, device=torch.device('cuda', device_index), local=device_index)


def close_distributed():
    import torch.distributed as dist
    if dist.is_initialized(): dist.destroy_process_group()


def amp_context(c):
    import torch
    if c.get('precision') in {'fp16', 'bf16'}:
        return torch.autocast('cuda', dtype=torch.float16 if c['precision'] == 'fp16' else torch.bfloat16)
    return contextlib.nullcontext()


def enable_checkpointing(model, c):
    if c.get('gradient_checkpointing', False):
        if not hasattr(model, 'gradient_checkpointing_enable'): raise ValueError('Model does not support gradient checkpointing')
        model.gradient_checkpointing_enable()
    return model


def prepare_model(model, c, ctx, ddp=True, move_to_device=True):
    if c.get('precision') == 'fp64': model = model.double()
    else: model = model.float()
    if move_to_device:model = model.to(ctx['device'])
    enable_checkpointing(model,c)
    if ddp and ctx['world'] > 1:
        from torch.nn.parallel import DistributedDataParallel
        model = DistributedDataParallel(model, device_ids=[ctx['local']], broadcast_buffers=True)
    return model


def make_optimizer(model, c):
    import torch
    kw = dict(lr=c['lr'], weight_decay=c.get('weight_decay', .01))
    name = c.get('optimizer', 'adamw')
    if name == 'sgd': return torch.optim.SGD(model.parameters(), momentum=c.get('momentum', 0.), **kw)
    if name == 'adam': return torch.optim.Adam(model.parameters(), **kw)
    if name == 'adamw': return torch.optim.AdamW(model.parameters(), **kw)
    if name == 'rmsprop': return torch.optim.RMSprop(model.parameters(), momentum=c.get('momentum', 0.), **kw)
    from transformers import Adafactor
    return Adafactor(model.parameters(), relative_step=False, scale_parameter=False, warmup_init=False, **kw)


def seed_worker(_):
    import torch
    seed = torch.initial_seed() % 2**32; random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError: pass


def make_loader(dataset, c, ctx, train=True, collate=None):
    import torch
    from torch.utils.data import DataLoader, IterableDataset
    from torch.utils.data.distributed import DistributedSampler
    sampler = None
    iterable = isinstance(dataset, IterableDataset)
    if ctx['world'] > 1 and not iterable:
        sampler = DistributedSampler(dataset, num_replicas=ctx['world'], rank=ctx['rank'], shuffle=train, seed=c.get('seed', 42))
    micro, _ = batch_sizes(c, ctx['world'])
    return DataLoader(dataset, batch_size=micro, shuffle=train and not iterable and sampler is None,
                      sampler=sampler, num_workers=c.get('num_workers', 2), pin_memory=True,
                      persistent_workers=c.get('num_workers', 2) > 0,
                      drop_last=train and c.get('drop_last', False), collate_fn=collate,
                      worker_init_fn=seed_worker,
                      generator=torch.Generator().manual_seed(c.get('seed', 42) + ctx['rank']))


def to_device(batch, ctx, c):
    import torch
    if isinstance(batch, Mapping): return {k: to_device(v, ctx, c) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)): return type(batch)(to_device(x, ctx, c) for x in batch)
    if hasattr(batch, 'to'):
        batch = batch.to(ctx['device'], non_blocking=True)
        if batch.is_floating_point() and c.get('precision') == 'fp64': batch = batch.to(torch.float64)
    return batch


def tokenizer_fingerprint(tokenizer):
    """Identify tokenization semantics, independently of the asset's directory."""
    data=dict(vocabulary=tokenizer.get_vocab(),special_ids={
        key:getattr(tokenizer,key,None) for key in ['pad_token_id','bos_token_id','eos_token_id','unk_token_id','mask_token_id','cls_token_id','sep_token_id']})
    backend=getattr(tokenizer,'backend_tokenizer',None)
    if backend is not None:
        spec=json.loads(backend.to_str())
        spec.pop('padding',None);spec.pop('truncation',None)
        data['backend']=spec
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def synchronize(ctx):
    if ctx.get('device') is not None:
        import torch
        torch.cuda.synchronize(ctx['device'])


def marker(name, ctx=None):
    directory = os.environ.get('GPU_PROFILE_COORD_DIR')
    if directory:
        rank = (ctx or {}).get('rank', 0)
        p = Path(directory) / f'{name}_{rank}'; p.touch()


def wait_marker(name, timeout=36000):
    directory = os.environ.get('GPU_PROFILE_COORD_DIR')
    if not directory: return
    deadline = time.monotonic() + timeout
    while not (Path(directory) / name).exists():
        if (Path(directory) / 'ABORT').exists(): raise RuntimeError('Profiler aborted')
        if time.monotonic() > deadline: raise TimeoutError('Waiting for profiler ' + name)
        time.sleep(.1)


def begin(c, ctx):
    synchronize(ctx)
    if ctx['rank'] == 0:
        print(json.dumps(dict(config=c,curated_code_version='2026-12-08',world_size=ctx['world']), sort_keys=True), flush=True)
    marker('READY', ctx); wait_marker('GO')
    synchronize(ctx)
    if ctx['rank'] == 0: print('FORMAL_START ' + str(time.time()), flush=True)


def finish(c, ctx, metrics):
    synchronize(ctx)
    if ctx['rank'] == 0:
        print(json.dumps(dict(experiment_id=c.get('experiment_id'), **metrics)), flush=True)
        print('FORMAL_END ' + str(time.time()), flush=True)
    marker('DONE', ctx); wait_marker('STOP')
    if ctx['rank'] == 0: print('STATUS: SUCCESS', flush=True)


def check_finite(loss, ctx):
    import torch
    import torch.distributed as dist
    bad = (~torch.isfinite(loss.detach())).any().to(dtype=torch.int32)
    if ctx['world'] > 1: dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item(): raise RuntimeError('Non-finite loss; experiment cannot be marked successful')


def train(model, loader, optimizer, c, ctx, loss_fn, evaluate=None, engine=None):
    """Count actual optimizer updates; consume complete epochs when requested."""
    import torch
    accum = c.get('grad_accum', 1)
    if engine is not None and accum != 1: raise ValueError('ZeRO comparison currently requires grad_accum=1')
    try: batches_per_epoch = len(loader)
    except TypeError: batches_per_epoch = None
    unit = c.get('scheduler_step', 'update')
    if unit == 'epoch' and c['stop_rule'] == 'updates' and batches_per_epoch is None:
        raise ValueError('Streaming fixed-update training needs scheduler_step=update')
    total = c['epochs'] if unit == 'epoch' else (c['updates'] if c['stop_rule'] == 'updates' else math.ceil(batches_per_epoch / accum) * c['epochs'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total))
    if c.get('parallelism') == 'fsdp':
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler(enabled=c.get('precision') == 'fp16')
    else: scaler = torch.amp.GradScaler('cuda', enabled=c.get('precision') == 'fp16')
    completed = epochs = attempts = skipped = 0; last_loss = None
    synchronize(ctx); start = time.monotonic()
    while c['stop_rule'] != 'epochs' or epochs < c['epochs']:
        if hasattr(loader.sampler, 'set_epoch'): loader.sampler.set_epoch(epochs)
        model.train(); iterator = iter(loader); seen = 0; epoch_start = time.monotonic()
        while True:
            batches = list(itertools.islice(iterator, accum))
            if not batches: break
            if engine is None: optimizer.zero_grad(set_to_none=True)
            for batch in batches:
                batch = to_device(batch, ctx, c)
                with amp_context(c): loss = loss_fn(batch)
                check_finite(loss, ctx); last_loss = float(loss.detach().item())
                scaled = loss / len(batches)
                if engine is None: scaler.scale(scaled).backward()
                else: engine.backward(scaled)
                seen += 1
            attempts += 1
            if engine is None:
                old = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                success = c.get('precision') != 'fp16' or scaler.get_scale() >= old
            else:
                engine.step(); success = not getattr(engine.optimizer, 'overflow', False)
            if success:
                completed += 1
                if unit == 'update': scheduler.step()
                if ctx['rank'] == 0 and (completed == 1 or completed % c.get('log_every', 25) == 0):
                    print(f'UPDATE {completed} loss={last_loss:.6f}', flush=True)
            else: skipped += 1
            if skipped > max(100, 10 * max(1, completed)): raise RuntimeError('Excessive FP16 overflow; stop target not satisfied')
            if c['stop_rule'] == 'updates' and completed >= c['updates']:
                if batches_per_epoch is not None and seen == batches_per_epoch:
                    epochs += 1
                    if unit == 'epoch':scheduler.step()
                synchronize(ctx)
                return dict(completed_optimizer_updates=completed, completed_epochs=epochs, attempted_updates=attempts,
                            fp16_skipped_updates=skipped, last_loss=last_loss, training_duration_s=time.monotonic()-start)
        if seen == 0: raise RuntimeError('Training loader produced no batches; check data, batch size and sharding')
        epochs += 1
        if unit == 'epoch': scheduler.step()
        if evaluate: evaluate()
        synchronize(ctx)
        if ctx['rank'] == 0: print(f'EPOCH {epochs}/{c["epochs"]} complete | {time.monotonic()-epoch_start:.2f}s', flush=True)
    if epochs != c['epochs']: raise RuntimeError('Epoch target not satisfied')
    synchronize(ctx)
    return dict(completed_optimizer_updates=completed, completed_epochs=epochs, attempted_updates=attempts,
                fp16_skipped_updates=skipped, last_loss=last_loss, training_duration_s=time.monotonic()-start)


def evaluate_classifier(model, loader, c, ctx):
    import torch
    import torch.distributed as dist
    model.eval(); totals = torch.zeros(3, dtype=torch.float64, device=ctx['device'])
    with torch.no_grad():
        for raw in loader:
            b = to_device(raw, ctx, c)
            with amp_context(c):
                if isinstance(b, dict):
                    out = model(**b); loss, logits, labels = out.loss, out.logits, b['labels']
                else:
                    x, labels = b; logits = model(x); loss = torch.nn.functional.cross_entropy(logits, labels)
            check_finite(loss, dict(ctx, world=1))
            totals[0] += loss.double() * labels.numel(); totals[1] += (logits.argmax(-1) == labels).sum(); totals[2] += labels.numel()
    if ctx['world'] > 1: dist.all_reduce(totals)
    if not totals[2].item(): raise RuntimeError('Evaluation loader is empty')
    result = dict(loss=(totals[0]/totals[2]).item(),accuracy=(totals[1]/totals[2]).item())
    if ctx['rank'] == 0: print('EVALUATION ' + json.dumps(result), flush=True)
    return result


def find_wikitext(path):
    root = Path(path)
    if root.is_file(): return root
    for pattern in ['**/wiki.train.tokens', '**/wiki.train.raw', '**/train.txt']:
        matches = sorted(root.glob(pattern))
        if matches: return matches[0]
    raise FileNotFoundError('WikiText training text not found under ' + str(root))


def token_blocks(tokens, length, objective='clm', cls_id=None, sep_id=None):
    """Pure token contract: causal labels are NOT pre-shifted."""
    payload = length - 2 if objective == 'mlm' else length
    if payload <= 0: raise ValueError('Token block too short')
    for start in range(0, len(tokens)-payload+1, payload):
        ids = list(tokens[start:start+payload])
        yield [cls_id] + ids + [sep_id] if objective == 'mlm' else ids


def wiki_dataset(path, tokenizer, c, ctx):
    import torch
    from torch.utils.data import IterableDataset
    class Wiki(IterableDataset):
        def __iter__(self):
            wi = torch.utils.data.get_worker_info(); wid, nw = (wi.id, wi.num_workers) if wi else (0, 1)
            shard, count = ctx['rank'] * nw + wid, ctx['world'] * nw
            objective = c.get('objective', 'clm'); payload = c['sequence_length'] - 2 if objective == 'mlm' else c['sequence_length']
            buf = []
            with Path(path).open(encoding='utf-8', errors='replace') as stream:
                for index, line in enumerate(stream):
                    if index % count != shard or not line.strip(): continue
                    buf.extend(tokenizer.encode(line.strip(), add_special_tokens=False))
                    while len(buf) >= payload:
                        ids = buf[:payload]; del buf[:payload]
                        if objective == 'mlm': ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
                        yield {'input_ids': ids}
    return Wiki()


def causal_collate(rows):
    import torch
    ids = torch.tensor([r['input_ids'] for r in rows], dtype=torch.long)
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids), labels=ids.clone())


def prompt_ids(tokenizer, length):
    seed = tokenizer.encode('Efficient artificial intelligence systems require reliable GPU computing infrastructure. ', add_special_tokens=False)
    if not seed: raise ValueError('Tokenizer produced an empty seed')
    return (seed * math.ceil(length/len(seed)))[:length]


def validate_lengths(rows, count, length):
    if len(rows) != count or any(len(x) != length for x in rows): raise RuntimeError('Generated request/token count differs from target')


def validate_power(path, expected_ranks=None):
    raw = Path(path).read_bytes()
    if len(raw) < 4: raise ValueError('Power header missing')
    ranks = struct.unpack('<i', raw[:4])[0]
    if ranks <= 0 or (expected_ranks and ranks != expected_ranks) or (len(raw)-4) % (16*ranks): raise ValueError('Power header/layout invalid')
    frames = (len(raw)-4)//(16*ranks)
    if frames < 2: raise ValueError('Too few complete power frames')
    previous = [-math.inf]*ranks
    for i, (t, power) in enumerate(struct.iter_unpack('<dd', raw[4:])):
        rank = i % ranks
        if not math.isfinite(t) or not math.isfinite(power) or t < 0 or power < 0 or t <= previous[rank]: raise ValueError('Invalid power sample')
        previous[rank] = t
    return dict(ranks=ranks, samples=frames, rank_last_seconds=previous, sha256=hashlib.sha256(raw).hexdigest())


def image_model(name, classes, resolution=224, cifar=False, implementation='torchvision'):
    import torch
    from torch import nn
    from torchvision import models
    key = name.lower().replace('-', '_')
    key = {'vit_b16':'vit_b_16', 'efficientnet_b0':'efficientnet_b0'}.get(key, key)
    if implementation == 'legacy_custom':
        if key != 'resnet50' or not cifar: raise ValueError('legacy_custom is the historical CIFAR ResNet50 only')
        class Block(nn.Module):
        
            def __init__(self, in_channels, out_channels, identity_downsample=None, stride=1):
                super().__init__()
                self.expansion = 4
                self.conv1 = nn.Conv2d(in_channels, out_channels, 1, 1, 0)
                self.bn1 = nn.BatchNorm2d(out_channels)
                self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride, 1)
                self.bn2 = nn.BatchNorm2d(out_channels)
                self.conv3 = nn.Conv2d(out_channels, out_channels * 4, 1, 1, 0)
                self.bn3 = nn.BatchNorm2d(out_channels * 4)
                self.relu = nn.ReLU()
                self.identity_downsample = identity_downsample
        
            def forward(self, x):
                identity = x
                x = self.relu(self.bn1(self.conv1(x)))
                x = self.relu(self.bn2(self.conv2(x)))
                x = self.bn3(self.conv3(x))
                if self.identity_downsample is not None:
                    identity = self.identity_downsample(identity)
                return self.relu(x + identity)
        class ResNet(nn.Module):
        
            def __init__(self, block, layers, image_channels, num_classes):
                super().__init__()
                self.in_channels = 64
                self.conv1 = nn.Conv2d(image_channels, 64, 3, 1, 1)
                self.bn1 = nn.BatchNorm2d(64)
                self.relu = nn.ReLU()
                self.maxpool = nn.MaxPool2d(3, 2, 1)
                self.layer1 = self._make_layer(block, layers[0], 64, 1)
                self.layer2 = self._make_layer(block, layers[1], 128, 2)
                self.layer3 = self._make_layer(block, layers[2], 256, 2)
                self.layer4 = self._make_layer(block, layers[3], 512, 2)
                self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
                self.fc = nn.Linear(512 * 4, num_classes)
        
            def forward(self, x):
                x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
                x = self.layer1(x)
                x = self.layer2(x)
                x = self.layer3(x)
                x = self.layer4(x)
                x = self.avgpool(x)
                x = x.reshape(x.shape[0], -1)
                return self.fc(x)
        
            def _make_layer(self, block, num_residual_blocks, out_channels, stride):
                identity_downsample = None
                layers = []
                if stride != 1 or self.in_channels != out_channels * 4:
                    identity_downsample = nn.Sequential(nn.Conv2d(self.in_channels, out_channels * 4, 1, stride), nn.BatchNorm2d(out_channels * 4))
                layers.append(block(self.in_channels, out_channels, identity_downsample, stride))
                self.in_channels = out_channels * 4
                for _ in range(num_residual_blocks - 1):
                    layers.append(block(self.in_channels, out_channels))
                return nn.Sequential(*layers)
        return ResNet(Block,[3,4,6,3],3,classes)
    if implementation != 'torchvision': raise ValueError('Unknown model implementation')
    if key not in {'resnet18','resnet50','resnet101','vgg16','vit_b_16','efficientnet_b0'}: raise ValueError('Unsupported vision model '+name)
    kw=dict(weights=None,num_classes=classes)
    if key=='vit_b_16':kw['image_size']=resolution
    model=getattr(models,key)(**kw)
    if cifar and key.startswith('resnet'):
        model.conv1=nn.Conv2d(3,64,3,1,1,bias=False);model.maxpool=nn.Identity()
    return model
