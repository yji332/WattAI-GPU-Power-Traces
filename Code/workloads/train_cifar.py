"""CIFAR classifier. Edit CONFIG; legacy and torchvision profiles are explicit."""
from common import ROOT, load_config

CONFIG = dict(stage_data=False,experiment_id='cifar_example',data_dir=str(ROOT/'datasets/CIFAR10'),dataset='CIFAR10',model='resnet50',
              implementation='legacy_custom',data_profile='legacy_split',validation_augmentation=True,
              batch_size=32,batch_scope='global',grad_accum=1,precision='fp32',optimizer='adam',lr=.001,
              weight_decay=.0005,momentum=0.,stop_rule='epochs',epochs=15,updates=500,scheduler_step='epoch',
              num_workers=2,seed=42,drop_last=False,log_every=100)

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    import torch
    from torchvision import datasets,transforms as T
    from torch.utils.data import Subset
    from common import setup_device,make_loader,image_model,prepare_model,make_optimizer,train,evaluate_classifier,begin,finish,close_distributed,batch_sizes
    ctx=setup_device(c)
    try:
        if c['dataset'] not in {'CIFAR10','CIFAR100'}:raise ValueError('dataset must be CIFAR10 or CIFAR100')
        if c['data_profile']=='legacy_split':
            norm=T.Normalize((.5,)*3,(.5,)*3)
            train_tf=T.Compose([T.ToTensor(),norm,T.RandomHorizontalFlip(),T.RandomCrop(32,padding=1,padding_mode='reflect')])
        elif c['data_profile']=='standard_full':
            norm=T.Normalize((.4914,.4822,.4465),(.247,.2435,.2616))
            train_tf=T.Compose([T.RandomCrop(32,padding=4),T.RandomHorizontalFlip(),T.ToTensor(),norm])
        else:raise ValueError('Unknown data_profile')
        eval_tf=T.Compose([T.ToTensor(),norm]);cls=getattr(datasets,c['dataset'])
        all_train=cls(c['data_dir'],train=True,download=False,transform=train_tf)
        test=cls(c['data_dir'],train=False,download=False,transform=eval_tf)
        if c['data_profile']=='legacy_split':
            ids=torch.randperm(len(all_train),generator=torch.Generator().manual_seed(c['seed'])).tolist();cut=int(.8*len(ids))
            tr=Subset(all_train,ids[:cut]);valbase=all_train if c['validation_augmentation'] else cls(c['data_dir'],train=True,download=False,transform=eval_tf)
            va=Subset(valbase,ids[cut:])
        else:tr,va=all_train,test
        loader=make_loader(tr,c,ctx);evalloader=make_loader(va,c,ctx,False);testloader=make_loader(test,c,ctx,False)
        model=prepare_model(image_model(c['model'],10 if c['dataset']=='CIFAR10' else 100,32,True,c['implementation']),c,ctx)
        opt=make_optimizer(model,c)
        def loss(b):return torch.nn.functional.cross_entropy(model(b[0]),b[1])
        begin(c,ctx);result=train(model,loader,opt,c,ctx,loss,lambda:evaluate_classifier(model,evalloader,c,ctx))
        result['test']=evaluate_classifier(model,testloader,c,ctx);result['effective_global_batch']=batch_sizes(c,ctx['world'])[1]
        finish(c,ctx,result)
    finally:close_distributed()
if __name__=='__main__':main()
