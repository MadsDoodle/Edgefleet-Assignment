"""One development-only gated classifier training run."""
import math

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from .labels import ACTIVITIES, DIM, T
from .weights import make_weights


def fit(build_model, X, y, sources, groups, indices, method, seed, epochs=60, batch=16,
        device='cuda'):
    """Train one member on the provided development indices."""
    indices = np.asarray(indices, dtype=int)
    torch.manual_seed(seed)
    model = build_model('gated', DIM, len(ACTIVITIES), T).to(device)
    rng = np.random.default_rng(seed)
    cw, sw = make_weights(indices, y, sources, groups, method)
    w = torch.tensor(cw, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=epochs * math.ceil(len(indices) / batch))
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=.1, reduction='none')
    losses = []

    for _ in (bar := tqdm(range(epochs), desc=f'{method} seed {seed}')):
        model.train()
        order = rng.permutation(len(indices))
        running = 0.
        for start in range(0, len(order), batch):
            pos = order[start:start + batch]
            ids = indices[pos]
            xb = torch.tensor(np.stack([X[i][rng.integers(len(X[i]))] for i in ids]), device=device)
            xb = xb + .02 * torch.randn_like(xb) * (xb != 0)
            target = torch.tensor(y[ids], device=device)
            weight = torch.tensor(sw[pos], device=device)
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss = (criterion(logits, target) * weight).sum() / (w[target] * weight).sum()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            running += loss.item() * len(ids)
        losses.append(running / len(indices))
        bar.set_postfix(loss=f'{losses[-1]:.4f}')
    return model.eval(), losses


@torch.no_grad()
def predict(model, X, indices, batch=16, device='cuda'):
    out = []
    for start in range(0, len(indices), batch):
        ids = indices[start:start + batch]
        xb = torch.tensor(np.stack([X[i][0] for i in ids]), device=device)
        logits, _ = model(xb)
        out.append(logits.softmax(-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def cpu_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}
