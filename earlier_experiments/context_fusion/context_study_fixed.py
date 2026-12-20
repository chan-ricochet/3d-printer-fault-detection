"""Supervised ASD3DP context experiment. Run in BeltWatch after multifault.py prepare.
Uses cached front-microphone log-mel features and reads synchronized raw telemetry.
Run python context_study_fixed.py --check, then python context_study_fixed.py.
Requires multifault/data.npz, multifault/audit.csv, and data/.../telemetry_sync/by_session.
Fault IDs 0 normal, 1 belt, 2 extrusion, 3 collision. All faults form one positive class.
Primary comparison is fusion versus audio. Other context heads are exploratory.
Each fold holds out complete sessions, uses the next block for validation and
trains on the other two. A shared frozen audio embedding is used within fold/seed.
FPR90 describes the ROC curve. The actual alarms use validation thresholds.
Stable windows have zero detected events. Density splits at the training normal
median event count. Unknown denotes insufficient coverage. Extruder velocity is
a telemetry proxy for activity, not a sensor measuring actual material flow.
Reference dataset: Kim et al., ASD3DP, DCASE 2026. This supervised protocol
differs from the paper's normal-only training and fixed test set.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, roc_curve, f1_score

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(min(4, torch.get_num_threads()))
TIME = 'release_time_seconds'
STATE = ['gcode_move_speed', 'toolhead_x', 'toolhead_y', 'extruder_velocity']
SPEED = ['speed_mean','speed_std','speed_changes']
MOTION = ['x_rate','y_rate','xy_rate','x_reversals','y_reversals']
EXTRUSION = ['extruding','retracting','extrusion_switches','feed_mean']
ALL = SPEED + MOTION + EXTRUSION
MODES = {'audio':[], 'speed':SPEED, 'motion':MOTION, 'extrusion':EXTRUSION,
         'speed_motion':SPEED+MOTION, 'speed_extrusion':SPEED+EXTRUSION,
         'motion_extrusion':MOTION+EXTRUSION, 'fusion':ALL, 'context_only':ALL}
SID = 'release_session_id'


def features(raw, starts):
    # Sparse status messages update only the fields that changed.
    raw = raw.copy()
    raw.columns = raw.columns.str.strip().str.lower().str.lstrip('﻿')
    t = raw.reindex(columns=[TIME]+STATE).apply(pd.to_numeric,errors='coerce')
    t = t.replace([np.inf,-np.inf],np.nan).dropna(subset=[TIME]).sort_values(TIME,kind='stable')
    stamps = t[TIME].to_numpy(dtype=float)
    times = starts[:, None] + np.arange(200)/20
    values = np.full((*times.shape,4),np.nan)
    if len(stamps):
        ix = stamps.searchsorted(times, side='right') - 1
        covered = (ix >= 0) & (times <= stamps[-1])
        values[covered] = t[STATE].ffill().to_numpy(dtype=float)[ix[covered]]
    speed,x,y,e = values.transpose(2,0,1)
    valid = np.isfinite(values).mean(axis=1)
    good_speed = valid[:,0] >= .9
    good_motion = valid[:,1:3].min(1) >= .9
    good_e = valid[:,3] >= .9

    def reversals(row):
        # Ignore stationary updates, count each change of direction once.
        moving = row[np.abs(row) > .05]
        return np.sum(moving[1:]*moving[:-1] < 0)

    dx,dy = np.diff(x),np.diff(y)
    changes = np.abs(np.diff(speed)) >= np.maximum(300., .2*np.abs(speed[:,:-1]))
    on = e > .05
    switches = (on[:,1:] != on[:,:-1]) & np.isfinite(e[:,1:]) & np.isfinite(e[:,:-1])
    frame = pd.DataFrame(index=np.arange(len(starts)))
    frame['speed_mean'] = pd.DataFrame(speed).mean(axis=1)
    frame['speed_std'] = pd.DataFrame(speed).std(axis=1,ddof=0)
    frame['speed_changes'] = changes.sum(1)
    for name,delta in zip(MOTION[:3],[abs(dx),abs(dy),np.hypot(dx,dy)]):
        frame[name] = np.nansum(delta,axis=1)/10
    frame['x_reversals'] = [reversals(row) for row in dx]
    frame['y_reversals'] = [reversals(row) for row in dy]
    frame['extruding'] = on.sum(1)/np.isfinite(e).sum(1).clip(1)
    frame['retracting'] = (e < -.05).sum(1)/np.isfinite(e).sum(1).clip(1)
    frame['extrusion_switches'] = switches.sum(1)
    frame['feed_mean'] = pd.DataFrame(e).mean(axis=1)
    for cols,ok in [(SPEED,good_speed),(MOTION,good_motion),(EXTRUSION,good_e)]:
        frame.loc[~ok,cols] = np.nan
    frame['events'] = frame[['speed_changes','x_reversals','y_reversals','extrusion_switches']].sum(axis=1,min_count=4)
    frame['state'] = np.select([frame.events.eq(0),frame.events.gt(0)],['stable','transition'],'unknown')
    frame['coverage'] = valid.min(1)
    for i,field in enumerate(STATE):
        frame[field+'_coverage'] = valid[:,i]
    frame.attrs['timestamp_count'] = len(stamps)
    frame.attrs['missing_fields'] = ','.join(k for k in [TIME]+STATE if k not in raw)
    frame.attrs['empty_fields'] = ','.join(k for k in STATE if k in raw and t[k].isna().all())
    return frame


def eligible(df):
    # Use the same feature groups across runs. Only check availability here.
    # All numerical preprocessing parameters come from each training partition.
    usable = []
    for group in (SPEED,MOTION,EXTRUSION):
        observed = df[group].notna().all(axis=1)
        if all(observed[~df.block.isin([fold,(fold+1)%4])].any() and
               observed[df.block == fold].any() for fold in range(4)):
            usable.extend(group)
    return usable


def load(root,out):
    base = root/'multifault'
    with np.load(base/'data.npz',allow_pickle=False) as d:
        audio = d['audio']
        df = pd.DataFrame(dict(clip_uid=d['uid'],release_session_id=d['session'],
                               block=d['block'],fault=d['y']))
    audit = pd.read_csv(base/'audit.csv',keep_default_na=False).set_index('clip_uid')
    if not audit.index.is_unique:
        raise ValueError('Duplicate clip IDs in multifault/audit.csv')
    audit = audit.loc[df.clip_uid].reset_index()
    if (df.clip_uid.duplicated().any() or not audit[SID].equals(df[SID])
        or not np.array_equal(audit.label,df.fault) or not audit.channel.eq('ch2').all()
        or not np.allclose(audit.clip_end_seconds-audit.clip_start_seconds,10)
        or audio.shape != (len(df),64,250) or not np.isfinite(audio).all()
        or df.groupby(SID).block.nunique().max()!=1 or set(df.block)!=set(range(4))):
        raise ValueError('Check the audio cache, session folds and ten-second manifest alignment.')
    df['start'] = audit.clip_start_seconds
    df['y'] = (df.fault != 0).astype(int)
    folders = list((root/'data').rglob('telemetry_sync/by_session'))
    if len(folders)!=1:
        raise FileNotFoundError(f'Expected one telemetry_sync/by_session under data, found {folders}')
    parts = []
    diagnostics = []
    for sid,group in df.groupby(SID):
        path = folders[0]/f'{sid}.csv'
        try:
            raw = pd.read_csv(path,low_memory=False)
        except (FileNotFoundError,pd.errors.EmptyDataError):
            raw = pd.DataFrame()
        f = features(raw,group.start.to_numpy(dtype=float))
        f.index = group.index
        info = dict(session=sid,clips=len(group),file_exists=path.is_file(),**f.attrs)
        for k in STATE:
            info[k+'_usable'] = int((f[k+'_coverage'] >= .9).sum())
        info['complete_clips'] = int((f.coverage >= .9).sum())
        if info['complete_clips'] < len(group):
            print(f"{sid}: complete {info['complete_clips']}/{len(group)}, "
                  f"absent={info['missing_fields'] or '-'}, empty={info['empty_fields'] or '-'}, "
                  f"valid timestamps={info['timestamp_count']}")
        diagnostics.append(info)
        parts.append(f)
    df = df.join(pd.concat(parts))
    pd.DataFrame(diagnostics).to_csv(out/'telemetry_check.csv',index=False)
    df.to_csv(out/'alignment.csv',index=False)
    print(pd.crosstab(df.fault,df.state))
    available = eligible(df)
    if not available:
        raise ValueError(f'No comparable telemetry groups. Check {out}/telemetry_check.csv and raw CSV headers.')
    print('Usable fusion features:', ', '.join(available))
    missing = df[available].isna().any(axis=1).sum()
    print(f'{missing}/{len(df)} clips need training-fold median imputation.')
    if missing:
        print('Missing telemetry can correlate with faults. Inspect telemetry_check.csv before interpreting results.')
    if df.state.eq('unknown').all():
        print('No fully observed transitions. State comparisons are unavailable.')
    print('Checks passed. Session details:',out/'telemetry_check.csv')
    return df,torch.from_numpy(audio).float().unsqueeze(1)


class AudioCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a,b in [(1,16),(16,32),(32,64)]:
            layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),
                           nn.SiLU(),nn.MaxPool2d(2)])
        self.layers = nn.Sequential(*layers,nn.AdaptiveAvgPool2d((4,1)),nn.Flatten(),
                                    nn.Linear(256,64),nn.LayerNorm(64),nn.SiLU())
        self.classifier = nn.Linear(64,1)

    def forward(self,x):
        return self.classifier(self.layers(x))


@torch.no_grad()
def predict(net,x,indices):
    net.eval()
    return torch.cat([net(x[i].to(DEVICE)).cpu() for i in indices.split(64)])


def fit(net,x,y,train,val,epochs,batch,seed):
    net.to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(),lr=.001)
    weight = (1-y[train].mean())/y[train].mean()
    loss = nn.BCEWithLogitsLoss(pos_weight=weight.to(DEVICE))
    order = torch.Generator().manual_seed(seed)
    best = -1
    for epoch in range(epochs):
        net.train()
        for ids in train[torch.randperm(len(train),generator=order)].split(batch):
            optim.zero_grad(set_to_none=True)
            error = loss(net(x[ids].to(DEVICE)),y[ids].to(DEVICE))
            error.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.)
            optim.step()
        score = roc_auc_score(y[val].numpy(),predict(net,x,val).numpy().ravel(),max_fpr=.10)
        if score > best:
            best = score
            weights = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
            chosen = epoch+1
    net.load_state_dict(weights)
    return chosen


def evaluate(y,score,alarm):
    pos = y == 1
    fp,tpr,_ = roc_curve(y,score,drop_intermediate=False)
    return dict(auroc=roc_auc_score(y,score),pauc=roc_auc_score(y,score,max_fpr=.1),
                fpr90=fp[tpr>=.9].min(),recall=alarm[pos].mean(),fpr=alarm[~pos].mean(),
                fp=int(alarm[~pos].sum()),missed=int((~alarm[pos]).sum()),
                accuracy=(alarm==y).mean(),f1=f1_score(y,alarm))


def fold_run(df,audio,fold,seed,args):
    torch.manual_seed(seed)
    train,val,test = [torch.from_numpy(np.flatnonzero(mask)) for mask in
        (~df.block.isin([fold,(fold+1)%4]),df.block==(fold+1)%4,df.block==fold)]
    y = torch.tensor(df.y.to_numpy(),dtype=torch.float32)[:,None]
    for ids in (train,val,test):
        if len(y[ids].unique())!=2:
            raise ValueError('Each partition needs healthy and faulty sessions')
    sd,mu = torch.std_mean(audio[train],dim=(0,3),keepdim=True)
    x = (audio-mu)/sd.clamp_min(.001)
    cnn = AudioCNN()
    epoch = fit(cnn,x,y,train,val,args.epochs,args.batch,seed)
    print(f'Fold {fold}, seed {seed}, CNN epoch {epoch}',flush=True)
    emb = predict(cnn.layers,x,torch.arange(len(df)))
    del x,cnn
    available = eligible(df)
    c = df[available]
    med = c.iloc[train.numpy()].median()
    if med.isna().any():
        raise ValueError('Missing training telemetry columns: '+str(list(med[med.isna()].index)))
    c = c.fillna(med)
    ref = c.iloc[train.numpy()]
    c = ((c-ref.mean())/ref.std().clip(lower=.001)).clip(-6,6)
    ctx = torch.tensor(c.reindex(columns=ALL,fill_value=0.).to_numpy(dtype=float),dtype=torch.float32)
    shifted = ctx.clone()
    held = df.iloc[test.numpy()]
    for _,g in held.groupby(SID):
        ids = torch.tensor(g.sort_values('start').index.to_list())
        shifted[ids] = ctx[ids.roll(len(ids)//2)]
    counts = df.iloc[train.numpy()].query('y == 0').events.dropna()
    cutoff = counts.median() if len(counts) else np.nan
    records = []
    for name,cols in MODES.items():
        if name not in ('context_only','fusion') and not set(cols).issubset(available):
            continue
        # Zero masking keeps initial weights, model capacity and minibatch order paired.
        torch.manual_seed(seed+1000)
        mask = torch.tensor([k in cols for k in ALL])
        inputs = torch.cat([torch.zeros_like(emb) if name=='context_only' else emb,ctx*mask],1)
        head = nn.Sequential(nn.Linear(inputs.shape[1],64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,1))
        head_epoch = fit(head,inputs,y,train,val,args.head_epochs,128,seed)
        validation = predict(head,inputs,val).flatten().numpy()
        positive = validation[y[val].flatten().numpy()==1]
        threshold = np.sort(positive)[len(positive)-int(np.ceil(.90*len(positive)))]
        variants = {name:inputs}
        if name=='fusion':
            variants['shifted'] = torch.cat([emb,shifted],1)
        for tag,z in variants.items():
            score = predict(head,z,test).flatten().numpy()
            rows = held[['clip_uid',SID,'fault','y','state','events']].copy()
            rows['density'] = np.select([rows.events<=cutoff,rows.events>cutoff],['low','high'],'unknown')
            rows = rows.assign(model=tag,fold=fold,seed=seed,cnn_epoch=epoch,head_epoch=head_epoch,
                               score=score,threshold=threshold,alarm=score>=threshold)
            records.append(rows)
    return pd.concat(records,ignore_index=True)


def report(pred,out):
    rows = []
    for (seed,fold,model),g in pred.groupby(['seed','fold','model']):
        rows.append(dict(seed=seed,fold=fold,model=model,**evaluate(g.y.to_numpy(),g.score.to_numpy(),g.alarm.to_numpy())))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out/'by_fold.csv',index=False)
    summary = metrics.drop(columns=['fold','seed','fp','missed']).groupby('model').mean()
    summary['fpr90_reduction_pp'] = 100*(summary.loc['audio','fpr90']-summary.fpr90)
    summary['recall_change_pp'] = 100*(summary.recall-summary.loc['audio','recall'])
    summary.to_csv(out/'comparison.csv')
    print(summary.round(4).to_string())
    paired = metrics.set_index(['model','seed','fold'])
    changes = paired.loc['fusion'] - paired.loc['audio']
    changes.to_csv(out/'fusion_minus_audio.csv')
    matched = changes.fpr90.mean() < 0
    operational = changes.fpr.mean() < 0 and changes.recall.mean() >= 0
    print('Lower mean FPR at >=90% recall on the ROC curve:', matched)
    print('Lower mean FPR with equal or higher mean recall at validation thresholds:', operational)
    print('Fold and seed pairs with lower FPR90:', int((changes.fpr90 < 0).sum()), '/', len(changes))
    if summary.loc['shifted','fpr90'] <= summary.loc['fusion','fpr90']:
        print('Shifted context matched or beat aligned context on FPR90. Timing benefit is unconfirmed.')
    normal = pred[pred.y==0]
    for field in ('state','density'):
        rates = normal.groupby(['model',field]).alarm.agg(['size','sum','mean']).rename(
            columns={'size':'clip_seed_pairs','sum':'false_alarms','mean':'fpr'})
        rates.to_csv(out/f'{field}_alarms.csv')
    pred[pred.y==1].groupby(['model','fault']).alarm.mean().to_csv(out/'fault_recall.csv')
    pred.to_csv(out/'predictions.csv',index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--out',type=Path,default=Path('context_results'))
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--head-epochs',type=int,default=20)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    if min(args.epochs,args.head_epochs,args.batch)<1 or len(set(args.seeds))!=len(args.seeds):
        parser.error('Use positive epochs and batch size and unique seeds')
    args.out.mkdir(parents=True,exist_ok=True)
    print('Device',DEVICE)
    torch.backends.cudnn.deterministic = True
    df,audio = load(args.root,args.out)
    if args.check:
        return
    results = []
    for seed in args.seeds:
        for fold in range(4):
            results.append(fold_run(df,audio,fold,seed,args))
    report(pd.concat(results,ignore_index=True),args.out)
    print('Fusion used:', ', '.join(eligible(df)))


if __name__=='__main__':
    main()
