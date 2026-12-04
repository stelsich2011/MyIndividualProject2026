"""Controlled validation-only fine-tuning with gradient and parameter diagnostics."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import paddle
from finetune_neural_recognizer import build_recognizer, batch_loss


def edit_distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--profile',choices=['overfit','overfit_full','head','partial','full','differential','ema','wide','contrast','synth25','synth50'],required=True)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--tag',default='contiguous')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    out=root/'data/processed/ml_stage2_20261203'/f'{args.profile}_{args.seed}_{args.tag}'
    out.mkdir(exist_ok=False)
    paddle.set_device('gpu:0');paddle.seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    ds=root/'data/processed/neural_runs/20261203_135336_96f8e7/dataset'
    rows=json.loads((ds/'labels.json').read_text(encoding='utf8'));images=np.load(ds/'images.npz')['images']
    wide_images={}
    width_groups={}
    if args.profile=='wide':
        for width in (320,640,960):
            saved=np.load(root/f'data/processed/ml_stage2_20261203/wide_{width}.npz')
            for index,image in zip(saved['indices'],saved['images']):
                wide_images[int(index)]=image
                width_groups[int(index)]=width
    chars=['']+(root/'build/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt').read_text(encoding='utf8').splitlines()+[' ']
    enc={c:i for i,c in enumerate(chars) if i}
    train=[i for i,r in enumerate(rows) if r['split']=='train' and r['text']]
    synthetic=[]
    if args.profile.startswith('synth'):
        extra=np.load(root/'data/processed/ml_stage2_20261203/synthetic_train.npz')['images']
        labels=json.loads((root/'data/processed/ml_stage2_20261203/synthetic_train.json').read_text(encoding='utf8'))['labels']
        synthetic=list(range(len(rows),len(rows)+len(extra)))
        rows.extend(dict(text=text,split='synthetic_train') for text in labels)
        images=np.concatenate([images,extra])
    validation=[i for i,r in enumerate(rows) if r['split']=='validation']
    model=build_recognizer(root/'build/PaddleOCR',len(chars))
    original=paddle.load(str(root/'data/processed/ml_improvement_20261203/best_reference/best.pdparams'))
    model.set_state_dict({k:original[k] for k in model.state_dict()})
    if args.profile in ('overfit','head'):
        for layer in (model.backbone,model.head.ctc_encoder):
            for p in layer.parameters():p.stop_gradient=True
    elif args.profile=='partial':
        for name,p in model.named_parameters():
            if name.startswith('backbone.'):p.stop_gradient=True
    if args.profile.startswith('overfit'):train=random.sample(train,32)
    learning_rate=1e-4 if args.profile in ('overfit','head') else 1e-5 if args.profile=='overfit_full' else 1e-6
    schedule=paddle.optimizer.lr.CosineAnnealingDecay(learning_rate,T_max=args.steps)
    scheduler=paddle.optimizer.lr.LinearWarmup(schedule,20,learning_rate*.1,learning_rate)
    parameters=[p for p in model.parameters() if not p.stop_gradient]
    if args.profile in ('differential','ema','wide'):
        for name,p in model.named_parameters():
            p.optimize_attr['learning_rate']=.1 if name.startswith('backbone.') else 1.
    optimizer=paddle.optimizer.AdamW(learning_rate=scheduler,parameters=parameters,weight_decay=1e-4,grad_clip=paddle.nn.ClipGradByGlobalNorm(5))
    loss_fn=paddle.nn.CTCLoss(blank=0,reduction='mean')
    reference=model.head.ctc_head.fc.weight.detach().clone()
    report=dict(profile=args.profile,seed=args.seed,train_n=len(train),val_n=len(validation),checkpoint_source='best_reference/best.pdparams',
        trainable_parameters=sum(np.prod(p.shape).item() for p in parameters),learning_rate=learning_rate,history=[],test_used=False)
    def tensor(indices,augment=False):
        if args.profile=='wide':
            width=max(width_groups[i] for i in indices)
            batch=np.full((len(indices),3,48,width),128,np.uint8)
            for position,index in enumerate(indices):batch[position,:,:,:width_groups[index]]=wide_images[index]
        else:batch=images[indices]
        if augment and args.profile=='contrast':
            batch=np.clip((batch.astype('float32')-128)*.8+128,0,255)
        return paddle.to_tensor(batch.astype('float32')/127.5-1)
    def evaluate(indices):
        model.eval();correct=0;errors=0;totalchars=0;empty=0;nonempty=0;blanks=0;blankfalse=0
        with paddle.no_grad():
            groups=[[i for i in indices if width_groups[i]==width] for width in (320,640,960)] if args.profile=='wide' else [indices]
            batches=[group[start:start+16] for group in groups for start in range(0,len(group),16)]
            for ii in batches:
                for i,tokens in zip(ii,model(tensor(ii)).argmax(-1).numpy()):
                    text=''.join(chars[int(token)] for k,token in enumerate(tokens) if token and (k==0 or token!=tokens[k-1]))
                    target=rows[i]['text']
                    if target:
                        nonempty+=1;correct+=text==target;errors+=edit_distance(target,text);totalchars+=len(target);empty+=not text
                    else:blanks+=1;blankfalse+=bool(text)
        return dict(correct=correct,n=nonempty,cer=errors/max(totalchars,1),empty=empty,blanks=blanks,blank_false=blankfalse)
    report['baseline_validation']=evaluate(validation)
    report['baseline_train_probe']=evaluate(train[:32])
    best=report['baseline_validation']['cer'];started=time.perf_counter();losses=[];ema=None
    for step in range(args.steps):
        candidates=train
        if args.profile=='wide':
            selected=random.choice(train)
            candidates=[i for i in train if width_groups[i]==width_groups[selected]]
        batch_size=max(4,16*320//width_groups[selected]) if args.profile=='wide' else 16
        batch=random.sample(candidates,min(batch_size,len(candidates)))
        if synthetic:
            count=4 if args.profile=='synth25' else 8
            batch=batch[:16-count]+random.sample(synthetic,count)
        model.train()
        for layer in model.sublayers():
            if isinstance(layer,paddle.nn.BatchNorm2D):layer.eval()
        if args.profile in ('head','overfit'):
            model.backbone.eval();model.head.ctc_encoder.eval()
        if args.profile=='wide':model.backbone.eval()
        logits=model(tensor(batch,augment=True)).transpose([1,0,2])
        seq=[[enc[c] for c in rows[i]['text']] for i in batch]
        loss=batch_loss(logits,seq,loss_fn)
        if not bool(paddle.isfinite(loss)):raise ValueError('Nonfinite loss')
        loss.backward()
        gradient=float(paddle.linalg.norm(model.head.ctc_head.fc.weight.grad))
        optimizer.step();optimizer.clear_grad();scheduler.step();losses.append(float(loss))
        if args.profile=='ema':
            state=model.state_dict()
            if ema is None:ema={k:v.detach().clone() for k,v in state.items()}
            else:
                for k,v in state.items():ema[k]=.99*ema[k]+.01*v.detach()
        if (step+1)%64==0 or step+1==args.steps:
            live=None
            if ema is not None:
                live={k:v.clone() for k,v in model.state_dict().items()};model.set_state_dict(ema)
            result=evaluate(validation);probe=evaluate(train[:32])
            entry=dict(step=step+1,loss=float(np.mean(losses[-64:])),validation=result,train_probe=probe,
                head_gradient_norm=gradient,head_weight_delta=float(paddle.linalg.norm(model.head.ctc_head.fc.weight-reference)),seconds=time.perf_counter()-started)
            report['history'].append(entry);print(json.dumps(entry),flush=True)
            if result['cer']<best:
                best=result['cer'];weights=dict(original);weights.update(model.state_dict());paddle.save(weights,str(out/'best.pdparams'))
            if live is not None:model.set_state_dict(live)
            (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            if args.profile.startswith('overfit') and probe['correct']==probe['n']:break
            if len(report['history'])>=3 and all(e['validation']['empty']>.9*result['n'] for e in report['history'][-3:]):break
    weights=dict(original);weights.update(model.state_dict());paddle.save(weights,str(out/'last.pdparams'))


if __name__=='__main__':main()
