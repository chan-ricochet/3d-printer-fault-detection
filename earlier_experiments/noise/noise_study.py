"""BeltWatch | python noise_study.py from the project directory.
The audio split in beltwatch_temporal/split.csv is a column subset of Kim et al., ASD3DP, DCASE 2026,
https://github.com/LUDO-Lab-Research/ASD3DP/tree/main/runs/splits/dcase2026_seed13711
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Paths reduced to basenames.
This experiment uses the split and front audio only. The telemetry column is ignored.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score, f1_score
from torch import nn
from torch.nn import functional as F

RATE = 16000
SIZE = 10 * RATE
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODELS = ('ae', 'denoising_ae', 'vae', 'denoising_vae')


def split_data():
    rows = pd.read_csv(Path(__file__).resolve().parents[2] / 'beltwatch_temporal' / 'split.csv')
    train = rows[rows.split == 'train']
    test = rows[rows.split == 'test']
    if (len(train) != 1000 or len(test) != 600 or rows.clip_uid.nunique() != 1600
            or set(train.release_session_id) & set(test.release_session_id)
            or set(train.fault_mode) != {'none'} or (test.fault_mode == 'none').sum() != 300
            or sorted(test.fault_mode.value_counts()) != [100, 100, 100, 300]):
        raise ValueError('Restore the original beltwatch_temporal/split.csv')
    return train, test


def waveform(path, background=False):
    rate, x = wavfile.read(path)
    if not background and (x.ndim != 1 or len(x) != 10 * rate):
        raise ValueError(f'Expected a ten-second mono clip: {path}')
    x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != RATE:
        x = resample_poly(x, RATE, rate)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f'Invalid audio: {path}')
    if background:
        x = np.resize(x, SIZE)
    x -= x.mean()
    rms = np.sqrt(np.mean(x ** 2))
    if rms <= 1e-10:
        raise ValueError(f'Silent clip: {path}')
    return x / rms


def read_clips(root, train, test):
    names = set(train.file) | set(test.file)
    paths = {p.name: p for p in root.rglob('*.wav') if p.name in names}
    missing = names - paths.keys()
    if missing:
        raise FileNotFoundError(f'{len(missing)} WAVs missing under {root}. '
                                f'Example: {min(missing)}. Check --data or run python multifault.py prepare.')
    def load(frame):
        waves = torch.empty(len(frame), SIZE)
        for i, name in enumerate(frame.file):
            waves[i] = torch.from_numpy(waveform(paths[name]))
            if (i + 1) % 200 == 0:
                print(f'Read {i+1}/{len(frame)}', flush=True)
        return waves
    return load(train), load(test)


def noise_banks(root):
    if root:
        parts = [sorted((root / k).rglob('*.wav')) for k in ('train', 'test')]
        if not all(parts):
            raise ValueError('Add distinct background WAV files to train/ and test/ under --noise.')
        banks = [np.stack([waveform(p, True) for p in part]) for part in parts]
        hashes = [{hashlib.sha256(x.tobytes()).digest() for x in bank} for bank in banks]
        if hashes[0] & hashes[1]:
            raise ValueError('Repeated noise clip across train and test')
        return [torch.from_numpy(b) for b in banks]
    # Independent Gaussian, pink and fan-like samples. No defect recordings.
    def generate(seed):
        rng = np.random.default_rng(seed)
        freq = np.fft.rfftfreq(SIZE, 1/RATE)
        time = np.arange(SIZE) / RATE
        samples = []
        for i in range(60):
            x = rng.standard_normal(SIZE)
            if i % 3 == 1:
                x = np.fft.irfft(np.fft.rfft(x) / np.sqrt(np.maximum(freq, 20)))
            if i % 3 == 2:
                phase = 2*np.pi*rng.uniform(45, 180)*time
                x = 0.3*x + np.sin(phase) + 0.5*np.sin(2*phase)
            samples.append((x / x.std()).astype('float32'))
        return torch.from_numpy(np.stack(samples))
    return generate(41), generate(52)


def mix(clean, bank, rng, snr=None):
    n = len(clean)
    noise = bank[torch.from_numpy(rng.integers(len(bank), size=n))].to(DEVICE)
    if snr is None:
        levels = rng.uniform(0, 20, size=n)
        gain = 10 ** (-levels / 20) * (rng.random(n) < 0.75)
    else:
        gain = np.full(n, 10 ** (-snr / 20))
    return clean + noise * torch.as_tensor(gain, dtype=torch.float32, device=DEVICE)[:, None]


class LogMel:
    def __init__(self):
        hz = torch.linspace(0, RATE/2, 257)
        edges = 700 * (torch.logspace(np.log10(1+40/700), np.log10(1+7800/700), 66) - 1)
        low, mid, high = edges[:-2,None], edges[1:-1,None], edges[2:,None]
        weights = torch.minimum((hz-low)/(mid-low), (high-hz)/(high-mid)).clamp_min(0)
        self.filters = F.normalize(weights, p=1, dim=1).to(DEVICE)
        self.window = torch.hann_window(400, device=DEVICE)

    def __call__(self, x):
        stft = torch.stft(x, 512, 160, 400, self.window, return_complex=True)
        power = self.filters @ stft[:, :, :1000].abs().square()
        return F.avg_pool1d(power, 4).clamp_min(1e-9).log().unsqueeze(1)


class Detector(nn.Module):
    def __init__(self, variational):
        super().__init__()
        self.vae = variational
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Flatten())
        self.mean = nn.Linear(64*8*31, 64)
        if self.vae:
            self.logvar = nn.Linear(64*8*31, 64)
        self.decoder = nn.Sequential(
            nn.Linear(64, 64*8*31), nn.Unflatten(1, (64, 8, 31)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1, output_padding=(0, 1)), nn.SiLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1))

    def forward(self, x):
        h = self.encoder(x)
        mu = self.mean(h)
        z = mu
        kl = mu.new_zeros(())
        if self.vae and self.training:
            logvar = self.logvar(h).clamp(-10, 8)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
        return self.decoder(z), kl


@torch.no_grad()
def scores(model, features, batch):
    model.eval()
    errors = []
    for x in features.split(batch):
        x = x.to(DEVICE)
        reconstructed, _ = model(x)
        errors.append((x - reconstructed).square().mean((1,2,3)).cpu())
    return torch.cat(errors).numpy()


def train_model(name, seed, args, waves, target, bank, features):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Detector(name.endswith('vae')).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    for epoch in range(args.epochs):
        model.train()
        total = 0.
        for idx in torch.randperm(len(target), generator=order).split(args.batch):
            y = target[idx].to(DEVICE)
            x = y
            if name.startswith('denoising'):
                x = features(mix(waves[idx].to(DEVICE), bank, rng))
            out, kl = model(x)
            loss = F.mse_loss(out, y) + args.beta * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item() * len(y)
        print(f'{name} seed {seed} epoch {epoch+1}/{args.epochs} loss {total/len(target):.5f}', flush=True)
    return model


def run(args, test, train_waves, test_waves, banks):
    mel = LogMel()
    clean = torch.cat([mel(x.to(DEVICE)).cpu() for x in train_waves.split(args.batch)])
    std, mean = torch.std_mean(clean, dim=(0, 3), keepdim=True)
    std = std.clamp_min(1e-5)
    target = (clean - mean) / std
    del clean
    mean, std = mean.to(DEVICE), std.to(DEVICE)

    def features(x):
        return (mel(x) - mean) / std

    labels = test.fault_mode.ne('none').to_numpy()
    results = []
    args.out.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for name in args.models:
            model = train_model(name, seed, args, train_waves, target, banks[0], features)
            # Fixed 95th percentile on unmodified normal training clips only.
            threshold = float(np.quantile(scores(model, target, args.batch), 0.95))
            torch.save(dict(weights=model.state_dict(), mean=mean.cpu(), std=std.cpu(),
                            threshold=threshold, model=name, seed=seed, beta=args.beta),
                       args.out / f'{name}_{seed}.pt')
            predictions = test[['clip_uid','release_session_id','fault_mode']].copy()
            for snr in (None, 20, 10, 0):
                condition = 'clean' if snr is None else f'{snr}dB'
                rng = np.random.default_rng(2026)
                chunks = []
                for block in test_waves.split(args.batch):
                    x = block.to(DEVICE)
                    if snr is not None:
                        x = mix(x, banks[1], rng, snr)
                    chunks.append(scores(model, features(x), args.batch))
                score = np.concatenate(chunks)
                pred = score > threshold
                predictions[condition + '_score'] = score
                predictions[condition + '_alarm'] = pred.astype(int)
                results.append(dict(model=name, seed=seed, condition=condition,
                    threshold=threshold, auroc=roc_auc_score(labels, score),
                    pauc=roc_auc_score(labels, score, max_fpr=0.1),
                    f1=f1_score(labels, pred), accuracy=(pred == labels).mean(),
                    false_alarm_rate=pred[~labels].mean(), recall=pred[labels].mean()))
            predictions.to_csv(args.out / f'{name}_{seed}.csv', index=False)
            frame = pd.DataFrame(results)
            frame.to_csv(args.out / 'by_seed.csv', index=False)
            summary = frame.groupby(['model','condition'], sort=False)[
                ['auroc','pauc','f1','accuracy','false_alarm_rate','recall']].mean()
            summary.to_csv(args.out / 'comparison.csv')
    print(summary.round(4).to_string())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--noise', type=Path, help='Directory with separate train and test background WAV folders')
    parser.add_argument('--out', type=Path, default=Path('noise_results'))
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--beta', type=float, default=0.01, help='Weight on mean per-coordinate KL')
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1 or args.beta < 0:
        parser.error('Use positive epochs and batch size, and non-negative beta.')
    print('Device', DEVICE, 'Noise', args.noise or 'synthetic')
    training, testing = split_data()
    train_x, test_x = read_clips(args.data, training, testing)
    run(args, testing, train_x, test_x, noise_banks(args.noise))
