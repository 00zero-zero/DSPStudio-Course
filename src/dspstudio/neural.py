"""Optional trainable residual CNN. Import torch only when requested."""
from pathlib import Path
from functools import lru_cache
from collections import defaultdict

import numpy as np


def model_factory(channels: int = 16):
    import torch.nn as nn

    class ResidualDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1, padding_mode="reflect"),
                                     nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1,
                                     padding_mode="reflect"), nn.ReLU(),
                                     nn.Conv2d(channels, 3, 3, padding=1, padding_mode="reflect"))

        def forward(self, noisy):
            return noisy - self.net(noisy)

    return ResidualDenoiser()


def load_model(path: str, memory_mib=256):
    path=Path(path).resolve()
    return _load_model(str(path),path.stat().st_mtime_ns,memory_mib)


@lru_cache(maxsize=1)
def _load_model(path, modified, memory_mib):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory(checkpoint["channels"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    def infer(frame: np.ndarray) -> np.ndarray:
        # Local tiles with an exact three-pixel receptive-field halo avoid full-frame activations.
        result = np.empty_like(frame)
        halo, tile = 3, 256
        groups=defaultdict(list)
        for y in range(0,frame.shape[0],tile):
            for x in range(0,frame.shape[1],tile):
                ey,ex=min(y+tile,frame.shape[0]),min(x+tile,frame.shape[1])
                sy,sx=max(0,y-halo),max(0,x-halo)
                hy,hx=min(frame.shape[0],ey+halo),min(frame.shape[1],ex+halo)
                groups[(hy-sy,hx-sx)].append((y,x,ey,ex,sy,sx,hy,hx))
        with torch.inference_mode():
            for (h,w),positions in groups.items():
                # Bound the estimated activation working set; batch equal-size tiles only.
                tile_bytes=h*w*4*(3+2*checkpoint["channels"]+3)
                batch=max(1,(memory_mib*2**20)//max(1,4*tile_bytes))
                for start in range(0,len(positions),batch):
                    selected=positions[start:start+batch]
                    patches=np.stack([frame[sy:hy,sx:hx] for _,_,_,_,sy,sx,hy,hx in selected])
                    tensor=torch.from_numpy(np.ascontiguousarray(patches.transpose(0,3,1,2)))
                    values=model(tensor.to(device)).clamp_(0,1).permute(0,2,3,1).cpu().numpy()
                    for value,(y,x,ey,ex,sy,sx,_,_) in zip(values,selected,strict=True):
                        result[y:ey,x:ex]=value[y-sy:ey-sy,x-sx:ex-sx]
        return result

    return infer


def train(source: str, destination: str, epochs: int = 5, patches: int = 512,
          sigma: float = 0.08, seed: int = 2026, channels: int = 16) -> dict:
    """Learn from clean source patches and validate on a disjoint temporal holdout."""
    import json
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from .media.video import inspect, uniform_frames

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    info = inspect(source)
    if min(info.width, info.height) < 16:
        raise ValueError("训练视频的两个空间维度均须至少为 16 像素。")
    patch = min(48, info.width, info.height)
    expected = max(2, info.frames or round(info.duration * float(info.rate)))
    split = max(1, int(0.8 * expected))
    groups = ([], [])
    limits = (patches, max(32, patches // 4))
    # Reservoir sample patches without retaining the full source video.
    seen = [0, 0]
    for i, raw in uniform_frames(source, info.rate):
        g = int(i >= split)
        for _ in range(4):
            y = rng.integers(0, info.height - patch + 1)
            x = rng.integers(0, info.width - patch + 1)
            sample = raw[y:y+patch, x:x+patch].copy()
            seen[g] += 1
            if len(groups[g]) < limits[g]:
                groups[g].append(sample)
            else:
                j = rng.integers(0, seen[g])
                if j < limits[g]:
                    groups[g][j] = sample
    if not all(groups):
        raise ValueError("需要足够的视频帧以划分独立训练集和验证集。")
    tensor = lambda group: torch.from_numpy(np.stack(group)).permute(0, 3, 1, 2).float() / 255
    training, valid = map(tensor, groups)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_factory(channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(training), batch_size=16, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    valid = valid.to(device)
    corrupted = (valid + sigma * torch.randn_like(valid)).clamp(0, 1)
    loss_fn = torch.nn.MSELoss()
    baseline = float(loss_fn(corrupted, valid))
    history = []
    for epoch in range(epochs):
        model.train()
        for (clean,) in loader:
            clean = clean.to(device)
            noisy = (clean + sigma * torch.randn_like(clean)).clamp(0, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(noisy), clean)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            mse = float(loss_fn(model(corrupted).clamp(0, 1), valid))
        history.append({"epoch": epoch + 1, "validation_mse": mse})
        print(f"Epoch {epoch+1}: validation MSE={mse:.6g}", flush=True)
    result = {"train_patches": len(training), "validation_patches": len(valid),
              "holdout_start_frame": split, "noise_sigma": sigma, "device": str(device),
              "seed": seed, "noisy_mse": baseline, "validation_mse": history[-1]["validation_mse"],
              "history": history, "source": str(Path(source).resolve())}
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"channels": channels, "state_dict": model.cpu().state_dict()}, path)
    path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
