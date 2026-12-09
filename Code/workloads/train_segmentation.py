"""Cityscapes UNet/DeepLab representative training; fixed 512-pixel crop."""
from common import ROOT,load_config
CONFIG=dict(stage_data=False,experiment_id="segmentation_example",data_dir=str(ROOT/"datasets/Cityscapes"),model="unet_resnet34",precision="fp32",batch_size=2,batch_scope="global",grad_accum=1,optimizer="sgd",lr=.1,momentum=.9,weight_decay=.0005,stop_rule="epochs",epochs=15,updates=500,scheduler_step="epoch",num_workers=4,seed=42,drop_last=True,log_every=25)

def build(c):
    from pathlib import Path
    import random,numpy as np,torch
    from torch import nn
    from torch.utils.data import Dataset
    from PIL import Image
    from torchvision import models
    from torchvision.models.segmentation import deeplabv3_resnet50
    from torchvision.transforms import functional as TF, InterpolationMode
    ID_TO_TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
    class CityscapesTrain(Dataset):
    
        def __init__(self, root, size=512):
            self.root = Path(root)
            self.size = size
            self.imgs = sorted((self.root / 'leftImg8bit/train').glob('*/*_leftImg8bit.png'))
            if not self.imgs:
                raise FileNotFoundError(f'No Cityscapes train images under {self.root}')
    
        def __len__(self):
            return len(self.imgs)
    
        def __getitem__(self, i):
            ip = self.imgs[i]
            city = ip.parent.name
            stem = ip.name.replace('_leftImg8bit.png', '')
            mp = self.root / 'gtFine/train' / city / f'{stem}_gtFine_labelIds.png'
            if not mp.exists():
                raise FileNotFoundError(mp)
            img = Image.open(ip).convert('RGB')
            mask = Image.open(mp)
            img = TF.resize(img, [512, 1024], interpolation=InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [512, 1024], interpolation=InterpolationMode.NEAREST)
            x = random.randint(0, 512)
            img = TF.crop(img, 0, x, 512, 512)
            mask = TF.crop(mask, 0, x, 512, 512)
            if random.random() < 0.5:
                img = TF.hflip(img)
                mask = TF.hflip(mask)
            img = TF.to_tensor(img)
            img = TF.normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            m = np.array(mask, dtype=np.uint8)
            out = np.full(m.shape, 255, dtype=np.uint8)
            for k, v in ID_TO_TRAIN.items():
                out[m == k] = v
            return (img, torch.from_numpy(out.astype(np.int64)))
    class Block(nn.Module):
    
        def __init__(self, cin, cout):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True), nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    
        def forward(self, x):
            return self.net(x)
    class UNetResNet34(nn.Module):
    
        def __init__(self, nc=19):
            super().__init__()
            r = models.resnet34(weights=None)
            self.conv1 = nn.Sequential(r.conv1, r.bn1, r.relu)
            self.pool = r.maxpool
            self.e1 = r.layer1
            self.e2 = r.layer2
            self.e3 = r.layer3
            self.e4 = r.layer4
            self.u4 = nn.ConvTranspose2d(512, 256, 2, 2)
            self.d4 = Block(512, 256)
            self.u3 = nn.ConvTranspose2d(256, 128, 2, 2)
            self.d3 = Block(256, 128)
            self.u2 = nn.ConvTranspose2d(128, 64, 2, 2)
            self.d2 = Block(128, 64)
            self.u1 = nn.ConvTranspose2d(64, 64, 2, 2)
            self.d1 = Block(128, 64)
            self.out = nn.Conv2d(64, nc, 1)
    
        def forward(self, x):
            c = self.conv1(x)
            e1 = self.e1(self.pool(c))
            e2 = self.e2(e1)
            e3 = self.e3(e2)
            e4 = self.e4(e3)
            x = self.d4(torch.cat([self.u4(e4), e3], 1))
            x = self.d3(torch.cat([self.u3(x), e2], 1))
            x = self.d2(torch.cat([self.u2(x), e1], 1))
            x = self.d1(torch.cat([self.u1(x), c], 1))
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            return self.out(x)
    ds=CityscapesTrain(c["data_dir"])
    if c["model"]=="unet_resnet34":model=UNetResNet34(19)
    elif c["model"]=="deeplabv3_resnet50":model=deeplabv3_resnet50(weights=None,weights_backbone=None,num_classes=19)
    else:raise ValueError("Unknown segmentation model")
    return ds,model

def main():
    c=load_config(CONFIG,__doc__)
    from common import local_work_dir,prepare_data
    local_work_dir();prepare_data(c)
    import torch
    from common import setup_device,make_loader,prepare_model,make_optimizer,train,begin,finish,close_distributed
    ctx=setup_device(c)
    try:
        ds,model=build(c);loader=make_loader(ds,c,ctx);model=prepare_model(model,c,ctx);opt=make_optimizer(model,c)
        def loss(b):
            z=model(b[0]);z=z["out"] if isinstance(z,dict) else z
            return torch.nn.functional.cross_entropy(z,b[1],ignore_index=255)
        begin(c,ctx);result=train(model,loader,opt,c,ctx,loss);finish(c,ctx,result)
    finally:close_distributed()
if __name__=="__main__":main()
