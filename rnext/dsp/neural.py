"""Optional self-supervised declipper. Only the Colab worker needs PyTorch.

Use real, reliable peaks from the current recording as targets by clipping them
again at a lower level. The last fifth of the track is excluded from training.
"""
from __future__ import annotations

import numpy as np

from rnext.dsp.clip_detector import detect_hard_clip_v2
from rnext.dsp.declip_methods import _enforce_consistency


def validation_clip(x, mask, level):
    """Create the same untouched test segment on the worker and on the CPU."""
    start = 4 * len(x) // 5
    target = x[start:start + 32768]
    threshold = level * .65
    test = target.clip(-threshold, threshold)
    # Existing clipped samples are never counted as true labels.
    score = (test != target) & ~mask[start:start + len(test)]
    return target, test, score, threshold


def validation_errors(target, score, estimate):
    """Sum squared errors over the same 16 chronological blocks on both hosts."""
    residual = np.where(score, estimate.astype(np.float64) - target, 0.)
    return np.array([np.sum(section**2) for section in np.array_split(residual, 16)])


def self_supervised(x, sr, torch, device, *, steps=120, bits=24):
    """Return a learned candidate with sign constraints and a validation MSE ratio."""
    mask, _ = detect_hard_clip_v2(x, sr, bits=bits)
    info = {"method": "self_supervised_conv1d", "clipped_samples_detected": int(mask.sum()),
            "steps": 0, "validated": False}
    if not mask.any() or len(x) < 8192:
        return x.copy(), {**info, "reason": "insufficient_evidence"}
    level = float(np.median(abs(x[mask])))
    target, test, scoring, test_level = validation_clip(x, mask, level)
    if scoring.sum() < 64:
        return x.copy(), {**info, "reason": "insufficient_validation_peaks"}

    torch.manual_seed(4309)
    nn = torch.nn
    layers = []
    for i, dilation in enumerate((1, 2, 4, 8, 16, 32)):
        layers.extend([nn.Conv1d(2 if i == 0 else 24, 24, 5, padding=2*dilation, dilation=dilation),
                       nn.SiLU()])
    # Begin with a small positive correction. A unit-scale softplus output
    # can push the whole stack into saturation on the first few sparse crops.
    head = nn.Conv1d(24, 1, 1)
    nn.init.constant_(head.bias, -1.65)
    net = nn.Sequential(*layers, head, nn.Softplus()).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    train_end = 4 * len(x) // 5
    train = torch.as_tensor(x[:train_end].T.copy(), device=device, dtype=torch.float32) / level
    known = torch.as_tensor(~mask[:train_end].T.copy(), device=device)
    offsets = torch.arange(1024, device=device)
    # Draw the same training crops on CPU and CUDA. Generate the small
    # schedule once so the optimizer loop never synchronizes to sample it.
    rng = torch.Generator(device="cpu").manual_seed(4309)
    shape = (steps, 16, 1)
    channels = torch.randint(train.shape[0], shape, generator=rng).to(device)
    starts = torch.randint(train_end - len(offsets) + 1, shape, generator=rng).to(device)
    limits = (.44 + .43 * torch.rand(shape, generator=rng)).to(device)
    for channel, start, limit in zip(channels, starts, limits):
        idx = start + offsets
        truth = train[channel, idx] / limit
        clipped = truth.clamp(-1, 1)
        lost = truth.abs() > 1
        valid = known[channel, idx] & lost
        estimate = net(torch.stack((clipped, lost.float()), dim=1)).squeeze(1)
        loss = ((estimate - (truth.abs() - 1)).square() * valid).sum() / valid.sum().clamp(min=1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
    info.update(steps=steps, level=level, validation_samples=int(scoring.sum()))

    def infer(audio, missing, ceiling):
        # A halo larger than the network's receptive radius prevents batch seams.
        out = audio.copy()
        with torch.no_grad():
            for i in range(0, len(audio), 65536):
                end = min(len(audio), i + 65536)
                if not missing[i:end].any():
                    continue
                window = slice(max(0, i - 256), end + 256)
                block = np.stack([audio[window].T / ceiling, missing[window].T], axis=1)
                features = torch.as_tensor(block, device=device, dtype=torch.float32)
                delta = net(features).squeeze(1).clamp(0, 1.5).cpu().numpy().T
                delta = delta[i-window.start:end-window.start]
                out[i:end] += ceiling * delta * missing[i:end] * np.sign(audio[i:end])
        return _enforce_consistency(out, audio, missing)

    guess = infer(test, test != target, test_level)
    mse = float(np.mean((guess[scoring] - target[scoring])**2))
    original = float(np.mean((test[scoring] - target[scoring])**2))
    ratio = mse / max(original, 1e-20)
    info.update(validation_mse_ratio=ratio, validated=bool(ratio < .9),
                validation_block_sse=validation_errors(target, scoring, guess).tolist())
    if not info["validated"]:
        return x.copy(), {**info, "reason": "held_out_error"}
    return infer(x, mask, level), info
