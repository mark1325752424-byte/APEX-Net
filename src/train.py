import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

if __package__:
    from .dataset import DOMAINS, ForecastDataset
    from .model import APEXNet
else:
    from dataset import DOMAINS, ForecastDataset
    from model import APEXNet


METRICS = ("CSI", "F1", "AUPRC", "POD", "FAR", "Precision")
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.90)


def criterion(logits, targets):
    return F.binary_cross_entropy_with_logits(logits, targets, reduction="mean")


def divide(x, y):
    return torch.where(y > 0, x.double() / y.clamp_min(1), 0.0)


def average_precision(probabilities, targets):
    scores, indices = probabilities.flatten(2).sort(dim=-1, descending=True)
    positives = targets.flatten(2).gather(-1, indices)
    hits = positives.cumsum(-1, dtype=torch.float64)
    ranks = torch.arange(1, scores.size(-1) + 1, device=scores.device)
    ends = torch.ones_like(scores, dtype=torch.bool)
    ends[..., :-1] = scores[..., :-1] != scores[..., 1:]
    recall = divide(hits, hits[..., -1:])
    levels = torch.where(ends, recall, 0.0).cummax(-1).values
    increments = torch.diff(levels, dim=-1, prepend=torch.zeros_like(levels[..., :1]))
    return (increments * hits / ranks).sum(-1)


def counts(probabilities, targets, threshold):
    prediction = probabilities >= threshold
    observed = targets.bool()
    tp = (prediction & observed).sum((-2, -1))
    fp = prediction.sum((-2, -1)) - tp
    fn = observed.sum((-2, -1)) - tp
    return tp, fp, fn


def frame_scores(tp, fp, fn, auprc):
    return torch.stack((
        divide(tp, tp + fp + fn),
        divide(2 * tp, 2 * tp + fp + fn),
        auprc,
        divide(tp, tp + fn),
        divide(fp, tp + fp),
        divide(tp, tp + fp),
    ), dim=-1)


def loader(data, shuffle=False):
    return DataLoader(data, batch_size=16, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def train_epoch(model, batches, optimizer, device):
    model.train()
    total = torch.zeros((), device=device, dtype=torch.float64)
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.detach() * x.size(0)
    return total.item() / len(batches.dataset)


@torch.no_grad()
def validation_bce(model, batches, device):
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    for x, y in batches:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        total += criterion(model(x), y) * x.size(0)
    return total.item() / len(batches.dataset)


def fit(model, args, directory, device):
    training = ForecastDataset(args.data, args.dataset, "train")
    validation = ForecastDataset(args.data, args.dataset, "val", training.statistics)
    train_batches = loader(training, shuffle=True)
    val_batches = loader(validation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best = float("inf")
    with (directory / "history.jsonl").open("w", encoding="utf-8") as stream:
        for epoch in range(1, 101):
            train_loss = train_epoch(model, train_batches, optimizer, device)
            val_loss = validation_bce(model, val_batches, device)
            if not np.isfinite([train_loss, val_loss]).all():
                raise FloatingPointError(epoch, train_loss, val_loss)
            record = {"epoch": epoch, "train_bce": train_loss, "val_bce": val_loss}
            if val_loss < best:
                best = val_loss
                torch.save({
                    "model": model.state_dict(),
                    "dataset": args.dataset,
                    "seed": args.seed,
                    "statistics": tuple(training.statistics),
                    **record,
                }, directory / "best.pt")
            print(json.dumps(record), file=stream, flush=True)
            print(json.dumps(record), flush=True)


def metrics(values):
    return dict(zip(METRICS, values.tolist()))


@torch.no_grad()
def evaluate(model, data, device):
    model.eval()
    leads = data.domain.leads
    totals = torch.zeros((len(THRESHOLDS), len(METRICS)), dtype=torch.float64, device=device)
    by_lead = torch.zeros((leads, len(METRICS)), dtype=torch.float64, device=device)
    candidate = torch.zeros(len(METRICS), dtype=torch.float64, device=device)
    pooled = torch.zeros(4, dtype=torch.int64, device=device)
    loss = torch.zeros((), dtype=torch.float64, device=device)
    for x, y in loader(data):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        a, _, z = model(x, return_fields=True)
        loss += criterion(z, y) * x.size(0)
        pa, pz = a.sigmoid(), z.sigmoid()
        ta, fa, ma = counts(pa, y, 0.50)
        candidate += frame_scores(ta, fa, ma, average_precision(pa, y)).mean(1).sum(0)
        ap = average_precision(pz, y)
        for i, tau in enumerate(THRESHOLDS):
            tp, fp, fn = counts(pz, y, tau)
            scores = frame_scores(tp, fp, fn, ap)
            totals[i] += scores.mean(1).sum(0)
            if tau == 0.50:
                by_lead += scores.sum(0)
                pooled += torch.stack((ta.sum(), fa.sum(), tp.sum(), fp.sum()))

    totals = totals.cpu() / len(data)
    by_lead = by_lead.cpu() / len(data)
    ta, fa, tz, fz = pooled.tolist()
    return {
        "bce": loss.item() / len(data),
        "mean": metrics(totals[THRESHOLDS.index(0.50)]),
        "lead": {str(k): metrics(row) for k, row in enumerate(by_lead, 1)},
        "threshold": {f"{t:.2f}": metrics(row) for t, row in zip(THRESHOLDS, totals)},
        "candidate": metrics(candidate / len(data)),
        "fp_removal": 1 - fz / fa if fa else 0.0,
        "tp_retention": tz / ta if ta else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DOMAINS, default="sichuan")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    domain = DOMAINS[args.dataset]
    model = APEXNet(domain.inputs, domain.leads).to(device)
    directory = args.output / args.dataset / str(args.seed)
    directory.mkdir(parents=True, exist_ok=True)
    if not args.test:
        fit(model, args, directory, device)
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["dataset"], checkpoint["seed"]) != (args.dataset, args.seed):
        raise ValueError(checkpoint["dataset"], checkpoint["seed"])
    model.load_state_dict(checkpoint["model"])
    test = ForecastDataset(args.data, args.dataset, "test", checkpoint["statistics"])
    results = evaluate(model, test, device)
    results["best_epoch"] = checkpoint["epoch"]
    results["val_bce"] = checkpoint["val_bce"]
    results["statistics"] = test.statistics._asdict()
    (directory / "test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results["mean"]))


if __name__ == "__main__":
    main()
