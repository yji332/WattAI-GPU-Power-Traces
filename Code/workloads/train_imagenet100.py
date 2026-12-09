"""One ImageNet100 entry for model, precision, resolution and GPU-count settings."""
from common import ROOT,load_config

CONFIG=dict(stage_data=False,experiment_id='imagenet100_example',data_dir=str(ROOT/'datasets/ImageNet100'),dataset_format='auto',
            model='resnet50',resolution=224,expected_classes=100,batch_size=32,batch_scope='global',grad_accum=1,
            precision='fp32',optimizer='sgd',lr=.1,momentum=.9,weight_decay=.0005,stop_rule='epochs',epochs=15,
            updates=500,scheduler_step='epoch',num_workers=4,seed=42,drop_last=False,log_every=100)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    from pathlib import Path
    import torch
    from torch.utils.data import Dataset
    from torchvision import datasets,transforms as T
    from common import setup_device,make_loader,image_model,prepare_model,make_optimizer,train,evaluate_classifier,begin,finish,close_distributed,batch_sizes
    ctx=setup_device(c)
    try:
        n=c['resolution'];norm=T.Normalize((.485,.456,.406),(.229,.224,.225))
        tf=T.Compose([T.RandomResizedCrop(n),T.RandomHorizontalFlip(),T.ToTensor(),norm])
        ef=T.Compose([T.Resize(max(n,round(n*256/224))),T.CenterCrop(n),T.ToTensor(),norm]);root=Path(c['data_dir'])
        fmt=c['dataset_format']
        if fmt=='auto':fmt='hf' if any((root/x).exists() for x in ['dataset_dict.json','state.json','dataset_info.json']) else 'imagefolder'
        if fmt=='imagefolder':
            tr=datasets.ImageFolder(root/'train',transform=tf)
            vd=next((root/x for x in ['validation','val','valid','test'] if (root/x).is_dir()),None)
            if vd is None:raise FileNotFoundError('ImageNet validation/val directory missing')
            va=datasets.ImageFolder(vd,transform=ef)
            if tr.classes!=va.classes:raise ValueError('Train/validation classes differ')
            classes=len(tr.classes)
        elif fmt=='hf':
            from datasets import load_from_disk
            data=load_from_disk(str(root))
            if not hasattr(data,'keys'):raise ValueError('Expected a HuggingFace DatasetDict')
            t=next((x for x in ['train','training'] if x in data),None)
            v=next((x for x in ['validation','val','valid','test'] if x in data),None)
            if t is None or v is None:raise ValueError('Train/validation split missing')
            columns=data[t].column_names
            image_key=next((x for x in columns if x.lower() in ['image','img','pixel_values']),None)
            label_key=next((x for x in columns if x.lower() in ['label','labels','class','target']),None)
            if image_key is None or label_key is None:raise ValueError('Image/label columns missing')
            class Wrapped(Dataset):
                def __init__(self,ds,transform):self.ds,self.transform=ds,transform
                def __len__(self):return len(self.ds)
                def __getitem__(self,i):
                    r=self.ds[i];return self.transform(r[image_key].convert('RGB')),int(r[label_key])
            labels=set(int(x) for x in data[t][label_key]);classes=len(labels)
            if labels!=set(range(classes)):raise ValueError('Labels must be contiguous and start at zero')
            tr,va=Wrapped(data[t],tf),Wrapped(data[v],ef)
        else:raise ValueError('dataset_format must be auto/imagefolder/hf')
        if classes!=c['expected_classes']:raise ValueError(f'Expected {c["expected_classes"]} classes, found {classes}')
        loader=make_loader(tr,c,ctx);ev=make_loader(va,c,ctx,False)
        model=prepare_model(image_model(c['model'],classes,n),c,ctx);opt=make_optimizer(model,c)
        def loss(b):return torch.nn.functional.cross_entropy(model(b[0]),b[1])
        begin(c,ctx);result=train(model,loader,opt,c,ctx,loss,lambda:evaluate_classifier(model,ev,c,ctx))
        result['effective_global_batch']=batch_sizes(c,ctx['world'])[1];finish(c,ctx,result)
    finally:close_distributed()
if __name__=='__main__':main()
