"""Offline audio check with eight real 10 s excerpts. No test metrics are computed."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from prepare import attach_motion, spectrogram, FEATURES
from train import Detector, DEVICE, MODES, fit_stats, seed_all, transform


def preview():
    root = Path("preview")
    df = attach_motion(pd.read_csv(root / "preview.csv"), root)
    audio = np.stack([spectrogram(root / f) for f in df.clip_audio_file])
    context = df[FEATURES].to_numpy(dtype="float32")
    assert audio.shape == (8, 64, 250) and np.isfinite(audio).all()
    assert context.shape == (8, 5) and np.isfinite(context).all()
    print("Device:", DEVICE, "| spectrograms:", audio.shape, "| motion:", context.shape)
    out = Path("preview_output")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "motion.csv", index=False)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.7), layout="constrained")
    for ax, i in zip(axes, [0, 4]):
        img = ax.imshow(audio[i], origin="lower", aspect="auto", extent=(0, 10, 0, 64),
                        vmin=-105, vmax=-32, cmap="magma")
        ax.set_title(f"{df.release_session_id[i]}  /  {df.protocol_axis[i].replace('_', ' ')}", loc="left")
        ax.set_ylabel("Mel band")
    axes[-1].set_xlabel("Time (seconds)")
    fig.colorbar(img, ax=axes, label="Power (dB, relative)")
    fig.savefig(out / "listen.png", dpi=160)
    plt.close(fig)
    seed_all(42)
    a, m = transform(audio, context, fit_stats(audio, context))
    y = torch.tensor(df.benchmark_label.eq("anomaly").to_numpy(), dtype=torch.float32, device=DEVICE)
    for mode in MODES:
        model = Detector(mode).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a.to(DEVICE), m.to(DEVICE)), y)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        loss.backward()
        opt.step()
        print(mode, sum(p.numel() for p in model.parameters()), "parameters, optimizer step OK")
    print("Preview passed. Two different operating protocols. No validation or performance claim.")


if __name__ == "__main__":
    preview()
