"""Train the handheld verifier from the v4 train split only."""
import argparse
import hashlib
import json
import random
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from verifier import crop_candidate, LABELS, normalize


def prepare(root, pose_archive, cache):
    audit = root / 'audit'
    coco = json.loads((audit / 'coco.json').read_text())
    mined = dict(map(json.loads, (audit / 'mined.jsonl').read_text().splitlines()))
    poses = zipfile.ZipFile(pose_archive)
    samples, labels, validation = [], [], []
    for row in map(json.loads, (audit / 'manifest.jsonl').read_text().splitlines()):
        key = row['key']
        if not (set(row['classes']) & {1,3,4} or row['source'] in ('COCO_contrast','hard0','reviewed_confusion')):
            continue
        cid = key[-12:] if key.startswith(('vc_','c4_','hard0_','coco_')) else None
        path = root/'train'/'images'/(key+'.jpg')
        im = cv2.imread(str(path))
        h,w = im.shape[:2]
        val = int(hashlib.sha256((cid or key).encode()).hexdigest()[:8],16)%10 == 0
        def box(x,y,b,d):
            return [(x-b/2)*w,(y-d/2)*h,(x+b/2)*w,(y+d/2)*h]
        def add(b, label):
            if max(b[2]-b[0], b[3]-b[1]) < 22 or min(b[2]-b[0],b[3]-b[1]) < 6:
                return
            samples.append(crop_candidate(im,b))
            labels.append(label)
            validation.append(val)
        targets=[]
        for line in (root/'train'/'labels'/(key+'.txt')).read_text().splitlines():
            k,*xy = map(float,line.split())
            if k in (1,3,4):
                b = box(*xy)
                targets.append(b)
                add(b,0 if k==1 else 1)
        if row['source']=='COCO_contrast':
            add(box(*coco[cid][3]),3)
        if row['source']=='reviewed_confusion':
            for pred in mined[cid]:
                add(pred[:4],1 if targets else 3)
        # A visible wrist well separated from annotated objects is a weak hand negative.
        if not cid:continue
        try: lines=poses.read('coco-pose/labels/train2017/'+cid+'.txt').splitlines()
        except KeyError:continue
        found=False
        for line in lines:
            r=list(map(float,line.split()))
            if len(r)!=56 or r[4]<.48:continue
            for idx in (9,10):
                x,y,v=r[5+3*idx:8+3*idx]
                u,t,v2=r[5+3*(idx-2):8+3*(idx-2)]
                if v!=2 or v2!=2:continue
                x=(x+.26*(x-u))*w;y=(y+.26*(y-t))*h
                side=r[4]*h*.18
                if not (0<x<w and 0<y<h):continue
                if any(a-side<x<c+side and b-side<y<d+side for a,b,c,d in targets):continue
                add([x-side/2,y-side/2,x+side/2,y+side/2],2)
                found=True;break
            if found:break
    poses.close()
    np.savez(cache,images=np.stack(samples),labels=labels,val=validation)
    print('Crops',np.bincount(labels),flush=True)


def train(args):
    from torchvision.transforms import v2
    torch.manual_seed(46);random.seed(46)
    cache=args.output.with_suffix('.npz')
    if not cache.exists():prepare(args.root,args.pose,cache)
    with np.load(cache) as f:
        x=torch.from_numpy(f['images']).permute(0,3,1,2).contiguous().to(args.device)
        y=torch.from_numpy(f['labels']).long().to(args.device)
        val=torch.from_numpy(f['val']).to(args.device)
    print('train, holdout',torch.bincount(y[~val]),torch.bincount(y[val]),flush=True)
    model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1]=torch.nn.Linear(1024,len(LABELS))
    model=model.to(args.device)
    for p in model.features[:6].parameters():p.requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=model.features.parameters(),lr=.00018),dict(params=model.classifier.parameters(),lr=.001)],weight_decay=.005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    aug=v2.Compose([v2.RandomHorizontalFlip(),v2.RandomAffine(10,translate=(.065,.065),scale=(.8,1.17)),v2.ColorJitter(.22,.22,.2),v2.RandomGrayscale(.12)])
    loss=torch.nn.CrossEntropyLoss(weight=(y[~val].bincount().float().mean()/y[~val].bincount()).sqrt(),label_smoothing=.025)
    best=-1
    for epoch in range(args.epochs):
        model.train();model.features[:6].eval()
        ids=torch.where(~val)[0];ids=ids[torch.randperm(len(ids))]
        for batch in ids.split(96):
            if len(batch)<2:continue
            opt.zero_grad(set_to_none=True)
            logits=model(normalize(aug(x[batch].float()/255)))
            err=loss(logits,y[batch]);err.backward();opt.step()
        sched.step();model.eval()
        with torch.no_grad():
            probs=torch.cat([model(normalize(x[b].float()/255)).softmax(1) for b in torch.where(val)[0].split(128)])
            gt=y[val];pred=probs[:,0]>=.65
            tp=int((pred & (gt==0)).sum());fp=int((pred & (gt!=0)).sum())
            fn=int((~pred & (gt==0)).sum())
            score=5*tp/max(5*tp+4*fp+fn,1)
            print(epoch+1,'tp fp fn container_fp',tp,fp,fn,int((pred & (gt==1)).sum()),'F0.5',round(score,4),flush=True)
            if score>best:
                best=score
                torch.save(dict(labels=LABELS,state_dict={k:v.cpu() for k,v in model.state_dict().items()},epoch=epoch+1),args.output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('pose',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--epochs',type=int,default=10)
    cv2.setNumThreads(1);torch.set_num_threads(3)
    train(parser.parse_args())
