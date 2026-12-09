"""YOLOv8m: explicit precision and epoch/update stop, adapted from validated experiment loop."""
from common import ROOT,load_config
CONFIG=dict(stage_data=False,experiment_id='detection_example',data_dir=str(ROOT/'datasets/COCO'),batch_size=16,precision='fp32',lr=.1,stop_rule='epochs',epochs=15,updates=500,model='yolov8m.yaml',resolution=640,num_workers=4,seed=42)

COCO_NAMES=['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    import inspect,json,math,random,time,os
    from pathlib import Path
    import torch,yaml
    from ultralytics.models.yolo.detect import DetectionTrainer
    from common import local_work_dir,setup_device,begin,finish
    if int(os.environ.get('WORLD_SIZE','1'))>1 or ('SLURM_PROCID' in os.environ and int(os.environ.get('SLURM_NTASKS','1'))>1):raise ValueError('This explicit YOLO trainer supports one GPU per experiment')
    ctx=setup_device(c,distributed=False);local=local_work_dir();data=Path(c['data_dir'])
    for name in ['images/train2017','images/val2017','labels/train2017','labels/val2017']:
        if not (data/name).is_dir():raise FileNotFoundError(data/name)
    config=local/'coco.yaml'
    config.write_text(yaml.safe_dump(dict(path=str(data),train='images/train2017',val='images/val2017',names=dict(enumerate(COCO_NAMES)))))
    random.seed(c['seed']);torch.manual_seed(c['seed']);torch.cuda.manual_seed_all(c['seed'])
    tf32=c['precision']=='tf32'
    torch.backends.cuda.matmul.allow_tf32=tf32;torch.backends.cudnn.allow_tf32=tf32
    torch.set_float32_matmul_precision('high' if tf32 else 'highest')
    if c['precision']=='bf16' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    overrides=dict(model=c['model'],data=str(config),epochs=c['epochs'],imgsz=c['resolution'],batch=c['batch_size'],
        device=0,optimizer='SGD',lr0=c['lr'],cos_lr=True,amp=False,pretrained=False,workers=c['num_workers'],
        cache=False,save=False,plots=False,val=False,verbose=False,nbs=c['batch_size'],patience=0,
        seed=c['seed'],project=str(local/'yolo'),name=c['experiment_id'],exist_ok=True)
    trainer=DetectionTrainer(overrides=overrides)
    # Ultralytics changed this private setup signature across installed versions.
    setup=trainer._setup_train
    if 'world_size' in inspect.signature(setup).parameters:setup(world_size=1)
    else:setup()
    model=trainer.model
    model=model.double() if c['precision']=='fp64' else model.float()
    model.train()
    # Explicit loop avoids Ultralytics amp=True silently selecting FP16 for BF16.
    epochs=c['epochs'];steps_per_epoch=len(trainer.train_loader)
    target=epochs*steps_per_epoch if c['stop_rule']=='epochs' else c['updates']
    # Rebuild after dtype conversion, keeping Ultralytics bias/norm/weight groups.
    optimizer=trainer.build_optimizer(model,name='SGD',lr=c['lr'],momentum=trainer.args.momentum,decay=trainer.args.weight_decay,iterations=target)
    lrf=trainer.args.lrf
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=lambda epoch:lrf+(1-lrf)*(1+math.cos(math.pi*epoch/epochs))/2)
    for group in optimizer.param_groups:group.setdefault('initial_lr',group['lr'])
    warmup=max(round(trainer.args.warmup_epochs*steps_per_epoch),100) if trainer.args.warmup_epochs>0 else 0
    scaler=torch.amp.GradScaler('cuda',enabled=c['precision']=='fp16')
    print(json.dumps(dict(config=c,updates_target=target,batches_per_epoch=steps_per_epoch,
        weight_dtype=str(next(model.parameters()).dtype),warmup_epochs=trainer.args.warmup_epochs,ema=False,
        gradient_accumulation=1,validation=False,ultralytics_version=__import__('ultralytics').__version__)),flush=True)
    begin(c,ctx)
    completed=0;attempts=0;completed_epochs=0;start=time.monotonic()
    for epoch in range(epochs if c['stop_rule']=='epochs' else max(epochs,math.ceil(target/steps_per_epoch))):
        model.train();seen=0
        close_mosaic=getattr(trainer.args,'close_mosaic',0)
        if close_mosaic and epoch==epochs-close_mosaic:
            if not hasattr(trainer,'_close_dataloader_mosaic'):raise RuntimeError('Installed Ultralytics lacks the expected mosaic-close API')
            trainer._close_dataloader_mosaic()
            if hasattr(trainer.train_loader,'reset'):trainer.train_loader.reset()
        if hasattr(trainer.train_loader.dataset,'epoch'):trainer.train_loader.dataset.epoch=epoch
        for raw in trainer.train_loader:
            attempts+=1
            if attempts>max(target*10,target+100):raise RuntimeError('Too many overflow retries')
            if warmup and completed<=warmup:
                fraction=min(1.,completed/warmup)
                factor=lrf+(1-lrf)*(1+math.cos(math.pi*epoch/epochs))/2
                for index,group in enumerate(optimizer.param_groups):
                    initial=trainer.args.warmup_bias_lr if index==0 else 0.
                    group['lr']=initial+(group['initial_lr']*factor-initial)*fraction
                    if 'momentum' in group:group['momentum']=trainer.args.warmup_momentum+(trainer.args.momentum-trainer.args.warmup_momentum)*fraction
            batch=trainer.preprocess_batch(raw)
            dtype=torch.float64 if c['precision']=='fp64' else torch.float32
            batch['img']=batch['img'].to(dtype=dtype)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',enabled=c['precision'] in {'fp16','bf16'},dtype=torch.bfloat16 if c['precision']=='bf16' else torch.float16):
                result=model(batch)
                loss=result[0] if isinstance(result,(tuple,list)) else result
                loss=loss.sum()
            if not torch.isfinite(loss).item():raise RuntimeError(f'Non-finite YOLO loss at update {completed+1}')
            # Epoch experiments are FP32. In FP16 fixed-update experiments retry
            # the same batch after scaling overflow, preserving the real update count.
            for retry in range(11):
                old=scaler.get_scale()
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
                scaler.step(optimizer);scaler.update()
                if c['precision']!='fp16' or scaler.get_scale()>=old:break
                if retry==10:raise RuntimeError('Repeated FP16 overflow')
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):
                    result=model(batch);loss=(result[0] if isinstance(result,(tuple,list)) else result).sum()
                if not torch.isfinite(loss).item():raise RuntimeError('Non-finite FP16 retry loss')
            completed+=1;seen+=1
            if completed==1 or completed%100==0 or completed==target:
                print(f'UPDATE {completed}/{target} epoch={epoch+1} loss={loss.item():.6f}',flush=True)
            if c['stop_rule']=='updates' and completed==target:break
        if seen==steps_per_epoch:completed_epochs+=1;scheduler.step()
        if c['stop_rule']=='epochs':
            if seen!=steps_per_epoch:raise RuntimeError('Incomplete COCO epoch')
            print(f'EPOCH {completed_epochs}/{epochs} complete',flush=True)
        if completed==target:break
    torch.cuda.synchronize()
    if completed!=target or (c['stop_rule']=='epochs' and completed_epochs!=epochs):raise RuntimeError('Training stop target not reached')
    print(json.dumps(dict(experiment_id=c['experiment_id'],completed_updates=completed,completed_epochs=completed_epochs,duration_s=time.monotonic()-start)),flush=True)
    finish(c,ctx,dict(completed_optimizer_updates=completed,completed_epochs=completed_epochs,duration_s=time.monotonic()-start))
if __name__=='__main__':main()
