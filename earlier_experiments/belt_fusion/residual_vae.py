"""Run from BeltWatch with python residual_vae.py. Uses the existing multifault cache.
Requires train.py, multifault.py and distill.py. Run again to reuse completed folds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import distill
from multifault import NAMES
from train import DEVICE, fit_stats, load_data, seed_all, transform


class ResidualBlock(nn.Module):
    def __init__(self, source, width):
        super().__init__()
        self.skip = nn.Conv2d(source, width, 1, bias=False) if source != width else nn.Identity()
        self.layers = nn.Sequential(
            nn.Conv2d(source, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width), nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(4, width),
        )

    def forward(self, x):
        return F.silu(self.layers(x) + self.skip(x))


class FaultNet(nn.Module):
    def __init__(self, variational):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 16), nn.SiLU(),
            ResidualBlock(16, 16), nn.AvgPool2d(2),
            ResidualBlock(16, 32), nn.AvgPool2d(2),
            ResidualBlock(32, 64),
        )
        # 64 channels x 8 frequency bands x two temporal statistics.
        self.features = nn.Sequential(nn.Linear(1024, 128), nn.LayerNorm(128), nn.SiLU())
        self.mu = nn.Linear(128, 64)
        self.motion = nn.Sequential(nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, 64))
        self.gate = nn.Linear(128, 64)
        self.classifier = nn.Sequential(nn.LayerNorm(64), nn.Dropout(.2), nn.Linear(64, 4))
        self.variational = variational
        if variational:
            self.logvar = nn.Linear(128, 64)
            self.decoder = nn.Sequential(nn.Linear(64, 256), nn.SiLU(), nn.Linear(256, 32 * 50))

    def encode(self, audio, motion):
        x = self.encoder(audio)
        pooled = torch.cat([x.mean(-1), x.std(-1, unbiased=False)], dim=1)
        features = self.features(pooled.flatten(1))
        mu = self.mu(features)
        context = self.motion(motion)
        gate = torch.sigmoid(self.gate(torch.cat([mu, context], dim=1)))
        logits = self.classifier(mu + gate * context)
        return logits, features, mu

    def forward(self, audio, motion):
        return self.encode(audio, motion)[0]

    def objective(self, audio, motion, y, weights, beta):
        logits, features, mu = self.encode(audio, motion)
        ce = F.cross_entropy(logits, y, weight=weights)
        if not self.variational:
            return ce
        # The supervised head uses the posterior mean. Sample only for decoding.
        logvar = self.logvar(features).clamp(-8, 6)
        z = mu + torch.exp(.5 * logvar) * torch.randn_like(mu)
        target = F.avg_pool2d(audio, (2, 5)).flatten(1)
        reconstruction = F.mse_loss(self.decoder(z), target)
        kl = .5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        return ce + .2 * (reconstruction + beta * kl)


@torch.inference_mode()
def predict(net, inputs, batch):
    net.eval()
    audio, motion = inputs
    outputs = []
    for a, m in zip(audio.split(batch), motion.split(batch)):
        outputs.append(net(a.to(DEVICE), m.to(DEVICE)).argmax(1).cpu())
    return torch.cat(outputs).numpy()


def fit(net, data, stats, train, val, args, stem, config):
    audio, motion = transform(data['audio'][train], data['context'][train], stats)
    valid = transform(data['audio'][val], data['context'][val], stats)
    y = torch.from_numpy(data['y'][train]).long()
    weights = torch.bincount(y).float().reciprocal().to(DEVICE)
    batches = DataLoader(TensorDataset(audio, motion, y), batch_size=args.batch,
                         shuffle=True, generator=torch.Generator().manual_seed(config['seed'] + config['fold']))
    opt = torch.optim.AdamW(net.parameters(), lr=.0006, weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00003)
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, args.epochs + 1):
        net.train()
        losses = []
        # Warm up the KL term over five epochs. No augmentation on validation/test.
        beta = config['beta'] * min(1., epoch / 5)
        for a, m, labels in batches:
            a, m, labels = a.to(DEVICE), m.to(DEVICE), labels.to(DEVICE)
            a = a + .04 * torch.randn_like(a)
            m = F.dropout(m, p=.15, training=True)
            opt.zero_grad(set_to_none=True)
            loss = net.objective(a, m, labels, weights, beta)
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss in {stem}')
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            opt.step()
            losses.append(loss.item())
        scheduler.step()
        pred = predict(net, valid, args.batch)
        truth = data['y'][val]
        f1 = f1_score(truth, pred, average='macro', zero_division=0)
        acc = (truth == pred).mean()
        print(f'{stem.name} epoch {epoch}: validation accuracy {acc:.4f}, macro F1 {f1:.4f}', flush=True)
        history.append(dict(epoch=epoch, loss=np.mean(losses), val_accuracy=acc, val_macro_f1=f1, beta=beta))
        if f1 > best:
            best, best_epoch = f1, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        elif epoch - best_epoch >= 4:
            break
    temp = stem.with_suffix('.tmp.pt')
    torch.save(dict(config=config, classes=NAMES, state=state, best_epoch=best_epoch,
                    stats={k: torch.as_tensor(v) for k, v in stats.items()}), temp)
    pd.DataFrame(history).to_csv(stem.with_suffix('.csv'), index=False)
    temp.replace(stem.with_suffix('.pt'))
    return state


def experiment(data, digest, blocks, args, folder):
    frames = []
    for fold in range(args.folds):
        test = blocks == fold
        val = blocks == (fold + 1) % args.folds
        train = ~(test | val)
        stats = fit_stats(data['audio'][train], data['context'][train])
        print(f'Fold {fold}: train {train.sum()}, validation {val.sum()}, test {test.sum()}')
        for mode in ('residual', 'beta_vae'):
            seed_all(args.seed + fold)
            net = FaultNet(mode == 'beta_vae').to(DEVICE)
            stem = folder / f'{mode}_fold{fold}'
            path = stem.with_suffix('.pt')
            config = dict(seed=args.seed, batch=args.batch, epochs=args.epochs, fold=fold,
                          mode=mode, beta=2.0 if net.variational else 0., digest=digest,
                          train=sorted(set(data['session'][train].tolist())),
                          validation=sorted(set(data['session'][val].tolist())))
            if path.exists():
                saved = torch.load(path, map_location='cpu', weights_only=True)
                if saved['config'] != config:
                    raise ValueError(f'Incompatible checkpoint {path}. Use another --out directory.')
                state = saved['state']
                print('Reusing', path)
            else:
                state = fit(net, data, stats, train, val, args, stem, config)
            net.load_state_dict(state)
            inputs = transform(data['audio'][test], data['context'][test], stats)
            pred = predict(net, inputs, args.batch)
            frames.append(pd.DataFrame(dict(model=mode, fold=fold, session=data['session'][test],
                clip_uid=data['uid'][test], group=data['group'][test],
                actual=np.array(NAMES)[data['y'][test]], predicted=np.array(NAMES)[pred])))
            del inputs, net
    return pd.concat(frames, ignore_index=True)


def compare(predictions, args, folder):
    baseline = Path('distillation') / f'folds{args.folds}' / f'seed{args.seed}' / 'predictions.csv'
    if baseline.is_file():
        old = pd.read_csv(baseline)
        old = old[old.model.isin(['audio', 'fusion', 'gated', 'gated_kd'])]
        keys = ['clip_uid', 'session', 'group', 'actual', 'fold']
        reference = predictions[predictions.model.eq('residual')][keys].sort_values('clip_uid')
        for model, part in old.groupby('model'):
            if not reference.reset_index(drop=True).equals(part[keys].sort_values('clip_uid').reset_index(drop=True)):
                raise ValueError(f'Incompatible {model} labels or test folds in {baseline}')
        predictions = pd.concat([old, predictions], ignore_index=True)
    else:
        print('Baseline file absent. Reporting both new networks only.')
    # The original report helper expects eight models. Compute arbitrary-size comparisons here.
    distill.mf.summarize(predictions, folder)
    rows = []
    for model, frame in predictions.groupby('model'):
        for fold, part in [*frame.groupby('fold'), ('pooled', frame)]:
            a, b = part.actual, part.predicted
            x, y = a.ne('normal'), b.ne('normal')
            rows.append(dict(model=model, fold=str(fold), n_clips=len(part), correct=int(a.eq(b).sum()),
                             accuracy=a.eq(b).mean(), binary_accuracy=x.eq(y).mean(),
                             binary_fault_f1=f1_score(x, y, zero_division=0),
                             false_alarms=int((~x & y).sum()), missed_faults=int((x & ~y).sum())))
    summary = pd.read_csv(folder / 'summary.csv', dtype={'fold': str})
    table = pd.DataFrame(rows).merge(summary, on=['model', 'fold'], validate='one_to_one')
    table.to_csv(folder / 'comparison.csv', index=False)
    sessions = predictions.assign(correct=predictions.actual.eq(predictions.predicted))
    sessions.groupby(['model', 'fold', 'session', 'actual']).correct.agg(
        ['size', 'sum', 'mean']).rename(columns={'size':'clips', 'sum':'correct', 'mean':'recall'}).to_csv(
            folder / 'per_session.csv')
    print(table[table.fold.eq('pooled')].sort_values('accuracy', ascending=False).round(5).to_string(index=False))
    print('Saved', folder / 'comparison.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folds', type=int, choices=[3, 4], default=4)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=Path('residual_results'))
    args = parser.parse_args()
    if args.batch < 1 or args.epochs < 1:
        parser.error('Batch size and epochs must be positive.')
    folder = args.out / f'folds{args.folds}' / f'seed{args.seed}'
    folder.mkdir(parents=True, exist_ok=True)
    data, digest = load_data(Path('multifault/data.npz'))
    blocks = distill.session_blocks(data, args.folds)
    print('Device:', DEVICE, '| Audio:', data['audio'].shape)
    predictions = experiment(data, digest, blocks, args, folder)
    compare(predictions, args, folder)
