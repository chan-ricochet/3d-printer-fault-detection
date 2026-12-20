"""Run alongside context_study_fixed.py. Supervised session-held-out experiment.
Primary comparison: gated vs audio using the same frozen audio representation.
Thresholds use validation positives only. FPR90 is a descriptive test ROC metric.
All reported differences are exploratory given previous inspection of these folds.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
import context_study_fixed as base

DEVICE = base.DEVICE
SID = base.SID
MODEL = 'MIT/ast-finetuned-audioset-10-10-0.4593'


def locate(root, df):
    audit = pd.read_csv(root/'multifault/audit.csv').set_index('clip_uid')
    names = [Path(p).name for p in audit.loc[df.clip_uid, 'clip_audio_file']]
    wanted = set(names)
    files = {}
    for path in (root/'data').rglob('*.wav'):
        if path.name in wanted:
            if path.name in files:
                raise ValueError(f'Duplicate WAV {path.name} under data/')
            files[path.name] = path
    if len(files) != len(names):
        raise ValueError(f'Check extracted front-channel WAVs. Found {len(files)} of {len(names)}. '
                         f'Example missing: {next(iter(wanted-files.keys()), "duplicate ID")}')
    return [files[name] for name in names]


def waveform(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    x, rate = sf.read(path, dtype='float32')
    if x.ndim != 1 or len(x) != 10*rate or not np.isfinite(x).all():
        raise ValueError(f'Expected ten seconds of mono audio: {path}')
    return resample_poly(x, 16000, rate)


@torch.inference_mode()
def extract(paths, cache, batch, model_id=MODEL):
    from transformers import ASTFeatureExtractor, ASTModel
    cache.mkdir(parents=True, exist_ok=True)
    net = None
    chunks = []
    for start in range(0, len(paths), 128):
        items = paths[start:start+128]
        identity = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in items]
        digest = hashlib.sha256(repr((model_id,identity,'pool-v1')).encode()).hexdigest()
        file = cache / f'{digest}.npy'
        if not file.exists():
            if net is None:
                print('Loading', model_id, flush=True)
                processor = ASTFeatureExtractor.from_pretrained(model_id)
                net, info = ASTModel.from_pretrained(model_id, use_safetensors=True,
                                                     output_loading_info=True)
                if info['missing_keys']:
                    raise RuntimeError(f"Missing encoder parameters: {info['missing_keys']}")
                net.to(DEVICE).eval()
            part = []
            for offset in range(0,len(items),batch):
                waves = [waveform(p) for p in items[offset:offset+batch]]
                inputs = processor(waves, sampling_rate=16000, return_tensors='pt')
                pooled = net(inputs.input_values.to(DEVICE)).pooler_output
                if not torch.isfinite(pooled).all():
                    raise ValueError(f'Non-finite embedding near clip {start+offset}')
                part.append(pooled.cpu().numpy())
            tmp = file.with_suffix('.tmp.npy')
            np.save(tmp, np.concatenate(part))
            tmp.replace(file)
        chunk = np.load(file, allow_pickle=False)
        if chunk.ndim != 2 or len(chunk)!=len(items) or not np.isfinite(chunk).all():
            raise ValueError(f'Invalid cache entry. Remove {file} and rerun.')
        chunks.append(chunk)
        print(f'Audio features {start+len(items)}/{len(paths)}',flush=True)
    return torch.from_numpy(np.concatenate(chunks)).float()


class Correction(nn.Module):
    """Residual is zero at initialization and when telemetry is absent."""
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width+1,16), nn.SiLU(), nn.Linear(16,1), nn.Sigmoid())
        self.delta = nn.Sequential(nn.Linear(width,24), nn.SiLU(), nn.Linear(24,1))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        logit, available, context = x[:,:1], x[:,1:2], x[:,2:]
        if self.training:
            available = available * (torch.rand_like(available) >= .25)
        gate = self.gate(torch.cat([logit.abs(),context],dim=1))
        return logit + available * gate * 2 * self.delta(context).tanh()


def calibrate(scores, labels):
    positives = np.sort(scores[labels==1])
    return positives[len(positives)-int(np.ceil(.9*len(positives)))]


def tune(inputs, y, train, val, seed, epochs):
    torch.manual_seed(seed)
    net = Correction(inputs.shape[1]-2).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(),lr=.003)
    weight = (1-y[train].mean())/y[train].mean()
    order = torch.Generator().manual_seed(seed)
    truth = y[val].numpy().ravel()
    best = None
    # Epoch zero is the exact audio fallback. Prefer lower validation FPR at 90% recall.
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            for ids in train[torch.randperm(len(train),generator=order)].split(128):
                x = inputs[ids].to(DEVICE)
                target = y[ids].to(DEVICE)
                logits = net(x)
                bce = F.binary_cross_entropy_with_logits(logits,target,pos_weight=weight.to(DEVICE))
                fp_cost = ((1-target)*logits.sigmoid().square()).mean()
                loss = bce + .5*fp_cost + .02*(logits-x[:,:1]).square().mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
        score = base.predict(net,inputs,val).numpy().ravel()
        threshold = calibrate(score,truth)
        key = ((score[truth==0]>=threshold).mean(),-roc_auc_score(truth,score,max_fpr=.1))
        if best is None or key < best:
            best = key
            chosen = epoch
            weights = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(weights)
    return net,chosen


def experiment(df, features, seed, fold, args):
    torch.manual_seed(seed)
    train,val,test = [torch.from_numpy(np.flatnonzero(m)) for m in (
        ~df.block.isin([fold,(fold+1)%4]),df.block==(fold+1)%4,df.block==fold)]
    y = torch.tensor(df.y.to_numpy(),dtype=torch.float32)[:,None]
    if any(y[i].unique().numel()!=2 for i in (train,val,test)):
        raise ValueError('Each partition requires both labels')
    if args.encoder == 'cnn':
        sd,mu = torch.std_mean(features[train],dim=(0,3),keepdim=True)
        x = (features-mu)/sd.clamp_min(.001)
        cnn = base.AudioCNN()
        base.fit(cnn,x,y,train,val,args.epochs,32,seed)
        emb = base.predict(cnn.layers,x,torch.arange(len(df)))
    else:
        sd,mu = torch.std_mean(features[train],dim=0)
        emb = ((features-mu)/sd.clamp_min(.0001)).clamp(-6,6)
    cols = base.eligible(df)
    raw = df[cols]
    ref = raw.iloc[train.numpy()]
    filled = raw.fillna(ref.median())
    stats = filled.iloc[train.numpy()]
    z = ((filled-stats.mean())/stats.std().clip(lower=.001)).clip(-6,6)
    ctx = torch.tensor(z.to_numpy(dtype=float),dtype=torch.float32)
    held = df.iloc[test.numpy()]
    train_events = df.iloc[train.numpy()].query('y==0').events.dropna()
    cutoff = train_events.median() if len(train_events) else np.nan
    rows = held[['clip_uid',SID,'fault','y','events','coverage']].copy()
    rows['density'] = np.select([held.events<=cutoff,held.events>cutoff],['low','high'],'unknown')
    rows['density_cutoff'] = cutoff
    results = []

    def record(name,scores,epoch,threshold=None):
        if threshold is None:
            threshold = calibrate(scores[val.numpy()],y[val].numpy().ravel())
        scores = scores[test.numpy()]
        results.append(rows.assign(model=name,seed=seed,fold=fold,epoch=epoch,
                                   threshold=threshold,score=scores,alarm=scores>=threshold))
        return threshold

    for name in ['audio','concat']:
        torch.manual_seed(seed+1000)
        inputs = torch.cat([emb,ctx if name=='concat' else torch.zeros_like(ctx)],1)
        head = nn.Sequential(nn.Linear(inputs.shape[1],64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1))
        chosen = base.fit(head,inputs,y,train,val,args.head_epochs,128,seed)
        logits = base.predict(head,inputs,torch.arange(len(df)))
        record(name,logits.numpy().ravel(),chosen)
        if name=='audio':
            audio = logits

    for name,columns in [('gated',cols),('gated_motion',base.MOTION)]:
        if not set(columns).issubset(cols) or (name=='gated_motion' and columns==cols):
            continue
        valid = torch.tensor(raw[columns].notna().all(axis=1).to_numpy(),dtype=torch.float32)[:,None]
        inputs = torch.cat([audio,valid,ctx[:,[cols.index(k) for k in columns]]],dim=1)
        net,chosen = tune(inputs,y,train,val,seed,args.head_epochs)
        logits = base.predict(net,inputs,torch.arange(len(df))).numpy().ravel()
        threshold = record(name,logits,chosen)
        print(f'Seed {seed} fold {fold} {name} best validation epoch {chosen}',flush=True)
        if name=='gated':
            shifted = inputs.clone()
            for _,g in held.groupby(SID):
                ids = torch.tensor(g.sort_values('start').index.to_list())
                shifted[ids,1:] = inputs[ids.roll(len(ids)//2),1:]
            scores = base.predict(net,shifted,torch.arange(len(df))).numpy().ravel()
            record('shifted',scores,chosen,threshold)
    return pd.concat(results,ignore_index=True)


def report(pred,df,out):
    groups = ['model','seed','fold']
    metrics = []
    for key,g in pred.groupby(groups):
        metrics.append(dict(zip(groups,key),**base.evaluate(g.y.to_numpy(),g.score.to_numpy(),g.alarm.to_numpy())))
    table = pd.DataFrame(metrics)
    table.to_csv(out/'by_fold.csv',index=False)
    summary = table.groupby('model')[['auroc','pauc','fpr90','fpr','recall','accuracy','f1']].mean()
    for col in ['fpr90','fpr','recall']:
        summary[col+'_change_pp'] = 100*(summary[col]-summary.loc['audio',col])
    summary.to_csv(out/'comparison.csv')
    print(summary.round(5).to_string())
    pairs = table.set_index(groups)
    changes = pairs.loc['gated']-pairs.loc['audio']
    changes.to_csv(out/'gated_minus_audio.csv')
    print('Lower mean FPR90:',changes.fpr90.mean()<0)
    print('Lower mean FPR and maintained recall:',changes.fpr.mean()<0 and changes.recall.mean()>=0)
    print('Audio fallback runs:',len(pred.query("model=='gated' and epoch==0")[['seed','fold']].drop_duplicates()))
    normal = pred[pred.y==0]
    normal.groupby(['model','density']).alarm.agg(['size','sum','mean']).to_csv(out/'density_alarms.csv')
    pred[pred.y==1].groupby(['model','fault']).alarm.mean().to_csv(out/'fault_recall.csv')
    stats = df.groupby(SID)[base.ALL+['events','coverage']].mean()
    sessions = normal.groupby(groups+[SID]).alarm.agg(clips='size',false_alarms='sum',fpr='mean').reset_index()
    sessions = sessions.join(stats,on=SID)
    sessions.to_csv(out/'sessions.csv',index=False)
    sessions[sessions.fold==3].to_csv(out/'fold3_sessions.csv',index=False)
    pred.to_csv(out/'predictions.csv',index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path)
    parser.add_argument('--encoder',choices=['ast','cnn'],default='ast')
    parser.add_argument('--batch',type=int,default=2,help='AST extraction batch size')
    parser.add_argument('--epochs',type=int,default=15,help='CNN epochs')
    parser.add_argument('--head-epochs',type=int,default=20)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if min(args.batch,args.epochs,args.head_epochs)<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error('Use positive batch/epoch counts and distinct seeds')
    out = args.out or Path('gated_'+args.encoder+'_results')
    out.mkdir(exist_ok=True,parents=True)
    torch.backends.cudnn.deterministic = True
    print('Device',DEVICE,'encoder',args.encoder)
    df,x = base.load(args.root,out)
    if args.encoder=='ast':
        del x
        paths = locate(args.root,df)
        print('Matched WAVs:',len(paths))
        if not args.check:
            x = extract(paths,args.root/'ast_cache',args.batch)
    if args.check:
        return
    results = [experiment(df,x,seed,fold,args) for seed in args.seeds for fold in range(4)]
    report(pd.concat(results,ignore_index=True),df,out)


if __name__=='__main__':
    main()
