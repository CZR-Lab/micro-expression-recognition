"""Choose boundary masking and class-prior correction on held training subjects."""
import argparse
from collections import Counter
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.base import clone
from sklearn.metrics import f1_score
from train_motion_cnn import RESULTS, LABELS, baseline_features, train_epochs, measures, write_rows


def adjust(prob, counts, power):
    weighted = prob / np.asarray(counts)**power
    return weighted / weighted.sum(axis=1, keepdims=True)


def subject_weights(groups, labels, fit, strength):
    if strength == 0:
        return None
    frequency = Counter((groups[i], labels[i]) for i in fit)
    weights = torch.ones(len(labels), dtype=torch.float32)
    weights[fit] = torch.tensor([frequency[groups[i], labels[i]]**-strength for i in fit])
    return weights


def run(archive, by_subject=False, region_consistency=False, region_queries=False, sample_times=4,
        peak_focused=False, hybrid=False, adjacent=False):
    torch.set_num_threads(3)
    maps_dir = RESULTS/("classification_motion_maps" if sample_times == 4 else "classification_region_queries_8")
    if peak_focused:
        maps_dir = RESULTS/("classification_region_queries_8_hybrid" if hybrid else "classification_region_queries_8_peak")
    if adjacent:
        maps_dir = RESULTS/"classification_region_queries_8_adjacent"
    with np.load(maps_dir/"maps.npz") as data:
        x = torch.from_numpy(data["maps"].astype(np.float32))
        ids, split, labels = [data[k] for k in ("sample_id","split","label")]
        if bool(data.get("peak_focused",False)) != peak_focused:
            raise ValueError("Motion-map sampling strategy does not match the experiment")
        if bool(data.get("hybrid_sampling",False)) != hybrid:
            raise ValueError("Motion-map hybrid setting does not match the experiment")
        if bool(data.get("adjacent_flow",False)) != adjacent:
            raise ValueError("Motion-map adjacent-flow setting does not match the experiment")
    if x.size(1) != sample_times:
        raise ValueError("Motion-map sampling count does not match the experiment")
    y = torch.tensor([LABELS.index(label) for label in labels])
    train = np.flatnonzero(split == "train")
    held = np.flatnonzero(split != "train")
    groups = np.array([sid.split("_")[0] for sid in ids])
    folder = RESULTS/"classification_grouped"
    models = joblib.load(folder/"members.joblib")
    features = baseline_features(archive, ids, models)
    folds = json.loads((folder/"metrics.json").read_text())["folds"]
    training_options = [(False, s) for s in (0, 0.5, 1)] if by_subject else [(False,0),(True,0)]
    if region_consistency:
        training_options = [(False,s) for s in (0,1,4)]
    if region_queries:
        training_options = [(False,s) for s in ((0,1) if sample_times == 4 else (0,))]
    experimental = by_subject or region_consistency or region_queries
    powers = (0.5,) if experimental else (0,0.25,0.5)

    def train_option(fit, check, masked, strength):
        weights = subject_weights(groups, labels, fit, strength) if by_subject else None
        return train_epochs(x,y,fit,check,[28],42,masked,weights,
                            consistency=strength if region_consistency or region_queries else 0,
                            region_queries=region_queries,adjacent=adjacent)
    scores = {(*k,p):[] for k,p in product(training_options,powers)}
    for fold in folds:
        mask = np.isin(groups[train],fold["held_subjects"])
        fit,check = train[~mask],train[mask]
        base = np.mean([clone(m).fit(features[k][fit],labels[fit]).predict_proba(features[k][check])
                        for k,(_,m) in models.items()],axis=0)
        for masked,strength in training_options:
            _,cnn = train_option(fit,check,masked,strength)
            for power in powers:
                pred = adjust((base+cnn[28])/2,np.bincount(y[fit]),power).argmax(1)
                scores[masked,strength,power].append(f1_score(y[check],pred,labels=range(6),average="macro",zero_division=0))
        print("Fold",fold["fold"],flush=True)
    choices = [k for k in scores if k[1] > 0] if by_subject or region_consistency else list(scores)
    masked,strength,power = max(choices,key=lambda k:np.mean(scores[k]))
    model,cnn = train_option(train,held,masked,strength)
    counts = np.bincount(y[train]).tolist()
    base = np.mean([m.predict_proba(features[k][held]) for k,(_,m) in models.items()],axis=0)
    prob = adjust((base+cnn[28])/2,counts,power)
    out = RESULTS/("classification_subject_weighted" if by_subject else "classification_balanced_fusion")
    if region_consistency:
        out = RESULTS/"classification_region_consistency"
    if region_queries:
        out = RESULTS/"classification_region_queries" if sample_times == 4 else maps_dir
    out.mkdir(exist_ok=True)
    torch.save(dict(state_dict=model.state_dict(),labels=LABELS,epoch=28,cnn_weight=0.5,
                    counts=counts,power=power,mask_boundary=masked,
                    subject_strength=strength if by_subject else 0,
                    region_consistency=strength if region_consistency or region_queries else 0,
                    architecture="region_queries" if region_queries else "motion_cnn",
                    sample_times=sample_times,peak_focused=peak_focused,hybrid_sampling=hybrid,
                    adjacent_flow=adjacent),out/"cnn.pt")
    report = dict(sample_times=sample_times,peak_focused=peak_focused,hybrid_sampling=hybrid,
                  mask_boundary=masked,power=power,adjacent_flow=adjacent,
                  subject_strength=strength if by_subject else 0,
                  region_consistency=strength if region_consistency or region_queries else 0,
                  cv={str(k if experimental else (k[0],k[2])):v for k,v in scores.items()})
    for subset in ("val","test"):
        mask = split[held] == subset
        report[subset] = measures(y[held][mask].numpy(),prob[mask].argmax(1))
        write_rows(out/f"{subset}_predictions.csv",[dict(sample_id=ids[i],label=labels[i],
                   predicted=LABELS[p.argmax()],**dict(zip(["p_"+c for c in LABELS],p)))
                   for i,p in zip(held[mask],prob[mask])])
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(masked,strength,power,{k:np.mean(v) for k,v in scores.items()},flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--by-subject",action="store_true")
    options.add_argument("--region-consistency",action="store_true")
    options.add_argument("--region-queries",action="store_true")
    parser.add_argument("--sample-times",type=int,choices=(4,8),default=4)
    parser.add_argument("--peak-focused",action="store_true")
    parser.add_argument("--hybrid",action="store_true")
    parser.add_argument("--adjacent-flow",action="store_true")
    args = parser.parse_args()
    if args.sample_times == 8 and not args.region_queries:
        parser.error("--sample-times 8 requires --region-queries")
    if args.peak_focused and args.sample_times != 8:
        parser.error("--peak-focused requires --sample-times 8")
    if args.hybrid and not args.peak_focused:
        parser.error("--hybrid requires --peak-focused")
    if args.adjacent_flow and (args.sample_times != 8 or args.peak_focused):
        parser.error("--adjacent-flow requires eight uniform sampling times")
    run(args.archive,args.by_subject,args.region_consistency,args.region_queries,args.sample_times,
        args.peak_focused,args.hybrid,args.adjacent_flow)
