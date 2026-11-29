"""Train a small spatial/temporal CNN and select checkpoints by held-subject F1."""
import argparse
import json
from pathlib import Path
import zipfile

import joblib
import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

from compare_landmarks import GEO_COLUMNS, landmark_motion
from short_apex_experiment import read_rows, write_rows
from train_classifier import LABELS, RESULTS, save_matrix


class MotionCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(12, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                                     nn.AvgPool2d(2), nn.Conv2d(16, 24, 3, padding=1),
                                     nn.BatchNorm2d(24), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)))
        self.head = nn.Sequential(nn.Linear(4 * 24 * 4, 48), nn.ReLU(), nn.Dropout(0.35), nn.Linear(48, 6))

    def forward(self, x, return_regions=False):
        # Shared spatial filters for all four instants. The head retains time order.
        encoded = self.encoder(x.flatten(0, 1))
        logits = self.head(encoded.reshape(x.size(0), -1))
        if return_regions:
            regions = encoded.mean(1).reshape(x.size(0), x.size(1), -1).softmax(-1)
            return logits, regions
        return logits


class RegionQueryCNN(nn.Module):
    """Shared ROI encoder and learned spatial queries on each motion map."""

    def __init__(self, adjacent=False):
        super().__init__()
        channels = 16
        self.adjacent = adjacent
        self.input_channels = 5 if adjacent else 2
        self.encoder = nn.Sequential(
            nn.Conv2d(self.input_channels, 12, 3, stride=2, padding=1), nn.GroupNorm(3, 12), nn.GELU(),
            nn.Conv2d(12, channels, 3, padding=1), nn.GroupNorm(4, channels), nn.GELU(),
        )
        self.position = nn.Parameter(torch.randn(36, channels) * 0.05)
        self.queries = nn.Parameter(torch.randn(4, 2, channels) * 0.25)
        self.head = nn.Sequential(
            nn.Linear(4 * 4 * (2 * channels + 1), 48), nn.GELU(),
            nn.Dropout(0.35), nn.Linear(48, 6),
        )

    def forward(self, x, return_regions=False):
        clips, times = x.shape[:2]
        rois = x[:, :, :12].reshape(clips, times, 4, 3, 12, 12)
        valid = rois[:, :, :, 2, 0, 0].bool()
        flow = rois[:, :, :, :2]
        if self.adjacent:
            local = x[:, :, 12:].reshape(clips, times, 4, 3, 12, 12)
            flow = torch.cat((flow, local), dim=3)
        tokens = self.encoder(flow.reshape(-1, self.input_channels, 12, 12))
        tokens = tokens.flatten(2).transpose(1, 2).reshape(clips, times, 4, 36, -1)
        attention = torch.einsum("btrsd,rqd->btrqs", tokens + self.position, self.queries).softmax(-1)
        local = torch.einsum("btrqs,btrsd->btrqd", attention, tokens).flatten(-2)
        local = local * valid.unsqueeze(-1)
        if times == 8:
            # Pair adjacent observations within each quarter. The classifier
            # head and its parameter count are identical for four and eight.
            valid_pairs = valid.reshape(clips, 4, 2, 4)
            counts = valid_pairs.sum(2)
            local = local.reshape(clips, 4, 2, 4, -1).sum(2) / counts.clamp_min(1).unsqueeze(-1)
            valid = counts > 0
        features = torch.cat((local, valid.unsqueeze(-1)), dim=-1)
        logits = self.head(features.flatten(1))
        if return_regions:
            return logits, attention
        return logits


def train_epochs(x, y, fit, predict, epochs, seed, mask_boundary=False, sample_weights=None,
                 consistency=0, region_queries=False, adjacent=False):
    torch.manual_seed(seed)
    model = RegionQueryCNN(adjacent) if region_queries else MotionCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    weights = torch.bincount(y[fit], minlength=6).float().rsqrt()
    criterion = nn.CrossEntropyLoss(weight=weights, reduction="none" if sample_weights is not None else "mean")
    probabilities = {}
    augmentation = torch.Generator().manual_seed(seed + 1)
    for epoch in range(1, max(epochs)+1):
        model.train()
        for ix in torch.tensor(fit)[torch.randperm(len(fit))].split(32):
            optimizer.zero_grad()
            batch = x[ix]
            if mask_boundary:
                # Occasionally remove the earliest or latest observation.
                # Keep the reference frame and both interior maps intact.
                boundary = torch.randint(0, 5, (len(ix),), generator=augmentation)
                batch[boundary == 0, 0] = 0
                batch[boundary == 1, -1] = 0
            if consistency:
                logits, regions = model(batch, return_regions=True)
                if region_queries:
                    valid = batch[:, :, 2:12:3, 0, 0].bool()[..., None, None]
                else:
                    valid = batch[:, :, 2::3].flatten(2).any(2).unsqueeze(-1)
                center = (regions * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
                region_loss = ((regions - center).square().sum(-1, keepdim=True) * valid).sum()
                region_loss = region_loss / valid.sum().clamp_min(1)
                if region_queries:
                    region_loss = region_loss * (regions.size(-1) / regions.size(-2))
            else:
                logits = model(batch)
            loss = criterion(logits, y[ix])
            if sample_weights is not None:
                batch_weights = sample_weights[ix]
                loss = (loss * batch_weights).sum() / (weights[y[ix]] * batch_weights).sum()
            if consistency:
                loss = loss + consistency * region_loss
            loss.backward()
            optimizer.step()
        if epoch in epochs:
            model.eval()
            with torch.inference_mode():
                probabilities[epoch] = torch.cat([model(x[ix]).softmax(1) for ix in
                                                  torch.tensor(predict).split(64)]).numpy()
    return model, probabilities


def baseline_features(archive, ids, members):
    base = read_rows(RESULTS / "classification_extended/short_clip_features.csv")
    phase = read_rows(RESULTS / "classification_grouped/phases.csv")
    arrays = {name: [] for name in members}
    with zipfile.ZipFile(archive) as z:
        for sid, row, extra in zip(ids, base, phase, strict=True):
            if sid != row["sample_id"] or sid != extra["sample_id"]:
                raise ValueError("Baseline feature order mismatch")
            with z.open("classification/{split}/{label}/{sample_id}/frames.jsonl".format(**row)) as f:
                shape = landmark_motion((json.loads(line) for line in f), int(extra["apex"]))
            full = {**row, **extra, **dict(zip(GEO_COLUMNS, shape))}
            for name, (columns, _) in members.items():
                # Match load_split's historical conversion for the frozen models,
                # including its treatment of numeric zero landmark deltas.
                arrays[name].append([float(full[c] or "nan") for c in columns])
    return {k: np.asarray(v) for k, v in arrays.items()}


def measures(true, pred):
    negative = [0, 1, 2, 4]
    return dict(n=len(true), correct=int(sum(true == pred)), accuracy=float(np.mean(true == pred)),
                macro_f1=f1_score(true, pred, labels=np.arange(6), average="macro", zero_division=0),
                within_negative_errors=int(sum(np.isin(true, negative) & np.isin(pred, negative) & (true != pred))),
                per_class=classification_report(true, pred, labels=np.arange(6), target_names=LABELS,
                                                output_dict=True, zero_division=0))


def run(folder, archive):
    torch.set_num_threads(3)
    with np.load(folder / "maps.npz", allow_pickle=False) as data:
        x = torch.from_numpy(data["maps"].astype(np.float32))
        ids, split, labels = (data[k] for k in ("sample_id", "split", "label"))
    if not torch.isfinite(x).all() or not (x[:, :, 2::3].flatten(1).sum(1) > 0).all():
        raise ValueError("Invalid map input")
    y = torch.tensor([LABELS.index(label) for label in labels])
    subjects = np.array([sid.split("_")[0] for sid in ids])
    train = np.flatnonzero(split == "train")
    holdout = np.flatnonzero(split != "train")
    previous = RESULTS / "classification_grouped"
    members = joblib.load(previous / "members.joblib")
    features = baseline_features(archive, ids, members)
    folds = json.loads((previous / "metrics.json").read_text())["folds"]
    epochs = (6, 16, 28)
    # Baseline, standalone CNN and a fixed equal-weight ensemble.
    choices = [(0, 0)] + [(e, w) for e in epochs for w in (1.0, 0.5)]
    scores = {choice: [] for choice in choices}
    seen = []
    for fold in folds:
        held = np.isin(subjects[train], fold["held_subjects"])
        fit, check = train[~held], train[held]
        seen.extend(check)
        base_prob = np.mean([clone(est).fit(features[k][fit], labels[fit]).predict_proba(features[k][check])
                             for k, (_, est) in members.items()], axis=0)
        _, cnn = train_epochs(x, y, fit, check, epochs, 42)
        for e, w in choices:
            p = base_prob if not w else (1-w) * base_prob + w * cnn[e]
            scores[e, w].append(measures(y[check].numpy(), p.argmax(1))["macro_f1"])
        print("Completed fold", fold["fold"], flush=True)
    if sorted(seen) != list(train):
        raise ValueError("Training folds do not partition the samples")
    new_choice = max(choices[1:], key=lambda c: np.mean(scores[c]))
    winner = max(choices, key=lambda c: np.mean(scores[c]))
    e, w = new_choice
    model, cnn = train_epochs(x, y, train, holdout, [e], 42)
    torch.save(dict(state_dict=model.state_dict(), labels=LABELS, epoch=e, cnn_weight=w), folder / "cnn.pt")
    base_prob = np.mean([est.predict_proba(features[k][holdout]) for k, (_, est) in members.items()], axis=0)
    candidate = w * cnn[e] + (1 - w) * base_prob
    metrics = dict(best_new=new_choice, cv_winner=winner,
                   fold_macro_f1={f"epoch_{e}_cnn_weight_{w}": s for (e,w),s in scores.items()})
    for name in ("val", "test"):
        mask = split[holdout] == name
        indices = holdout[mask]
        ps = candidate[mask]
        pred = ps.argmax(1)
        true = y[indices].numpy()
        metrics[name] = dict(previous=measures(true, base_prob[mask].argmax(1)), candidate=measures(true, pred))
        write_rows(folder / f"{name}_predictions.csv", [
            dict(sample_id=ids[i], label=labels[i], predicted=LABELS[p],
                 **dict(zip(["p_" + c for c in LABELS], prob)))
            for i,p,prob in zip(indices,pred,ps)])
        if name == "test":
            save_matrix(confusion_matrix(true, pred, labels=np.arange(6)), folder / "confusion_matrix.png")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    print("Best new option:", new_choice, "overall:", winner, "test correct:", metrics["test"]["candidate"]["correct"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--folder", type=Path, default=RESULTS / "classification_motion_maps")
    args = parser.parse_args()
    run(args.folder, args.archive)
