"""Frozen SSLAM L12 front/rear extraction and 1-NN scoring, compatible with Run 21.
No downloaded Python code is executed. Only the verified safetensors weights are used.
"""
import hashlib
import io
import math
from pathlib import Path
import shutil
import subprocess
import urllib.request

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.nn import functional as F
from safetensors.torch import load_file

URL = "https://huggingface.co/ta012/SSLAM_pretrain/resolve/main/model.safetensors"
SHA = "8ec670adb241c710422ddd894ff1bade142ef0b25cf1ee68577aa45f89432298"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def weights(cache, device):
    dest = cache / "model.safetensors"
    if not dest.exists():
        print("Downloading frozen SSLAM weights (~344 MiB)", flush=True)
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as file:
            shutil.copyfileobj(response, file)
        if digest(tmp) != SHA:
            raise ValueError(f"Unexpected checkpoint. Download {URL} to {dest} and verify the checksum.")
        tmp.replace(dest)
    elif digest(dest) != SHA:
        raise ValueError(f"Incorrect SHA-256 for {dest}")
    return load_file(str(dest), device=device)


def locate(root, names, cache):
    def scan():
        paths = {}
        for path in (root / "data").rglob("*.wav"):
            if path.name in names:
                if path.name in paths:
                    raise ValueError(f"Two files named {path.name} under data/")
                paths[path.name] = path
        return paths

    paths = scan()
    missing = names - paths.keys()
    if missing:
        listing = cache / "missing_wavs.txt"
        listing.write_text("\n".join(sorted(missing)) + "\n", encoding="utf-8")
        archives = [p for p in (root / "archives").glob("*.001") if "clip" in p.name.lower()]
        binary = shutil.which("7z") or shutil.which("7zz")
        if not binary and Path(r"C:\Program Files\7-Zip\7z.exe").is_file():
            binary = r"C:\Program Files\7-Zip\7z.exe"
        if len(archives) == 1 and binary:
            print(f"Extracting {len(missing)} selected WAVs from {archives[0]}", flush=True)
            subprocess.run([binary, "x", str(archives[0]), "-aos", "-o" + str(root / "data"),
                            "-ir@" + str(listing)], check=True)
            paths = scan()
        if names - paths.keys():
            raise FileNotFoundError(f"Missing {len(names - paths.keys())} WAVs. Extract the clipped "
                                    f"archive volumes under {root / 'data'}. See {listing}.")
    return paths


def waveform(path):
    x, rate = sf.read(path, dtype="float32")
    if x.ndim != 1 or len(x) != 10 * rate or not np.isfinite(x).all():
        raise ValueError(f"Expected ten seconds of mono sound in {path}")
    if rate != 16000:
        x = resample_poly(x, 16000, rate).astype(np.float32)
    # Match the authors' intermediate 16 kHz PCM16 stereo staging.
    stream = io.BytesIO()
    sf.write(stream, x, 16000, format="WAV", subtype="PCM_16")
    stream.seek(0)
    return torch.from_numpy(sf.read(stream, dtype="float32")[0])


def filterbank(waves):
    """Kaldi-compatible log filterbanks. 25 ms windows, 10 ms hop, 128 mel bands."""
    x = waves - waves.mean(dim=1, keepdim=True)
    frames = x.unfold(1, 400, 160)
    frames = frames - frames.mean(dim=2, keepdim=True)
    previous = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
    window = torch.hann_window(400, periodic=False)
    power = torch.fft.rfft((frames - .97 * previous) * window, n=512).abs().square()
    low = 1127 * math.log(1 + 20 / 700)
    high = 1127 * math.log(1 + 8000 / 700)
    edges = low + torch.arange(130)[:, None] * ((high - low) / 129)
    frequencies = 1127 * (1 + torch.arange(256) * 31.25 / 700).log()
    left, centre, right = edges[:-2], edges[1:-1], edges[2:]
    filters = torch.minimum((frequencies - left) / (centre - left),
                            (right - frequencies) / (right - centre)).clamp_min(0)
    mel = (power[..., :-1] @ filters.T).clamp_min(torch.finfo(torch.float32).eps).log()
    mel = F.pad(mel, (0, 0, 0, 1024 - mel.size(1)))
    return ((mel + 4.268) / 9.138).unsqueeze(1)


@torch.inference_mode()
def encode(waves, params):
    def pair(name):
        return params["model." + name + ".weight"], params["model." + name + ".bias"]

    def norm(x, name):
        return F.layer_norm(x, (768,), *pair(name), eps=1e-6)

    patch = pair("local_encoder.proj")
    x = F.conv2d(filterbank(waves).to(patch[0].device), *patch, stride=16)
    tokens = x.flatten(2).transpose(1, 2)
    tokens = tokens + params["model.fixed_positional_encoder.positions"][:, :512]
    cls = params["model.extra_tokens"].expand(len(waves), -1, -1)
    x = norm(torch.cat([cls, tokens], dim=1), "pre_norm")
    for layer in range(12):
        prefix = f"blocks.{layer}."
        qkv = F.linear(x, *pair(prefix + "attn.qkv")).reshape(len(waves), 513, 3, 12, 64)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attention = ((q * .125) @ k.transpose(-2, -1)).softmax(dim=-1)
        mixed = (attention @ v).transpose(1, 2).reshape_as(x)
        x = norm(x + F.linear(mixed, *pair(prefix + "attn.proj")), prefix + "norm1")
        hidden = F.gelu(F.linear(x, *pair(prefix + "mlp.fc1")))
        x = norm(x + F.linear(hidden, *pair(prefix + "mlp.fc2")), prefix + "norm2")
    return x[:, 1:].reshape(len(waves), 64, 8, 768).mean(1).flatten(1).cpu().numpy()


def embeddings(df, root, cache, batch):
    pairs = [(front.replace("_ch2_", "_ch1_"), front) for front in df.file]
    names = {name for pair in pairs for name in pair}
    if len(names) != 2 * len(df) or any(Path(name).name != name for name in names):
        raise ValueError("Check channel identifiers in split.csv")
    paths = locate(root, names, cache)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device", device, flush=True)
    params = None
    chunks = []
    for start in range(0, len(pairs), batch):
        current = pairs[start:start+batch]
        files = [paths[name] for pair in current for name in pair]
        signature = hashlib.sha256(("sslam-v1-" + SHA).encode())
        for path in files:
            signature.update(path.name.encode())
            signature.update(digest(path).encode())
        target = cache / (signature.hexdigest() + ".npy")
        if not target.exists():
            if params is None:
                params = weights(cache, device)
            encoded = encode(torch.stack([waveform(path) for path in files]), params)
            temp = target.with_suffix(".tmp")
            with temp.open("wb") as handle:
                np.save(handle, encoded)
            temp.replace(target)
        data = np.load(target, allow_pickle=False)
        if data.shape != (len(files), 6144) or not np.isfinite(data).all():
            raise ValueError(f"Invalid cached embeddings. Delete {target} and rerun.")
        chunks.append(data)
        if start % (batch * 10) == 0 or start + batch >= len(pairs):
            print(f"Pairs {start + len(current)}/{len(pairs)}", flush=True)
    return np.concatenate(chunks).reshape(len(pairs), 2, 6144)


def nearest(features, ntrain):
    x = torch.from_numpy(np.ascontiguousarray(features))
    bank = x[:ntrain]
    squared = x.square().sum(1)
    distances = squared[:, None] + squared[None, :ntrain] - 2 * (x @ bank.T)
    distances[:ntrain].fill_diagonal_(torch.inf)
    values = distances.clamp_min(0).sqrt().amin(1).numpy()
    return values[ntrain:], float(np.quantile(values[:ntrain], .95))


def raw_scores(df, ntrain, root, cache, batch):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cache.mkdir(parents=True, exist_ok=True)
    features = embeddings(df, root, cache, batch)
    rear, front = features[:, 0], features[:, 1]
    result = pd.DataFrame(index=df.index[ntrain:])
    thresholds = {}
    for key, view in [("near_only", rear), ("residual_view", rear - .5 * front)]:
        result[key], thresholds[key] = nearest(view, ntrain)
    return result, thresholds
