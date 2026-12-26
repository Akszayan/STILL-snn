#!/usr/bin/env python3
"""Weight-drift & optimizer-update dynamics experiment (n=15 seeds, ABCA/CBAC).

Directly measures WHY zero-state SGD wins at 0 B replay, Adam & local RMS
overshoot at 0 B replay, and STILL/Adam surge ahead with 16 KiB replay:
  - Total L2 weight drift ||W_t - W_0||_2 & relative drift ||W_t - W_0|| / ||W_0||
  - Mean per-step update norm ||dW_t||_2 (live + replay)
  - Fraction of weights hitting clamp bounds (+/- 2.0)
  - Periodic Env-A retention curve across the stream
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn as nn

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

from still_ml.ann import GRURiskPredictor
from still_ml.ann.baselines import MLPRiskPredictor, OnlineANNCLAgent, evaluate_stream_ann
from still_ml.common import compute_prediction_metrics
from still_ml.runners.run_level1_ann import load_env_splits
from still_ml.snn import STILLv2OnlineAgent, STILLv2SpikingPredictor, evaluate_stream_snn_v2, train_offline_init_snn_v2


def _flat_params(m: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in m.parameters() if p.requires_grad or True]).clone()


def _flat_weights_only(m: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for n, p in m.named_parameters() if "weight" in n or "bias" in n]).clone()


def _train_ann(model, x, y, epochs, lr, bs, pw, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), float(pw)))
    for _ in range(epochs):
        perm = rng.permutation(x.shape[0])
        for i in range(0, x.shape[0], bs):
            idx = perm[i : i + bs]
            bx = torch.as_tensor(x[idx], dtype=torch.float32)
            by = torch.as_tensor(y[idx], dtype=torch.float32)
            logits, _ = model(bx, None)
            loss = crit(logits, by)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _run_trace(model, adapt_fn, eval_fn, splits, stages, stride: int = 250):
    w0 = _flat_weights_only(model)
    w0_norm = float(w0.norm().item()) + 1e-12
    prev = w0.clone()
    step_norms = []
    drift_pts = []
    step = 0
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            adapt_fn(xs[i], ys[i])
            step += 1
            if step % stride == 0:
                cur = _flat_weights_only(model)
                d_step = float((cur - prev).norm().item()) / stride
                drift = float((cur - w0).norm().item())
                step_norms.append(d_step)
                drift_pts.append({
                    "step": step,
                    "env": st,
                    "l2_drift": drift,
                    "rel_drift": drift / w0_norm,
                    "mean_step_norm": d_step,
                    "clip_frac": float((cur.abs() >= 1.999).float().mean().item()),
                })
                prev = cur
    cur = _flat_weights_only(model)
    final_drift = float((cur - w0).norm().item())
    yts, yps = eval_fn()
    auroc = float(compute_prediction_metrics(yts, yps)["auroc"])
    return {
        "final_auroc": auroc,
        "final_l2_drift": final_drift,
        "final_rel_drift": final_drift / w0_norm,
        "mean_step_norm": float(np.mean(step_norms)) if step_norms else 0.0,
        "max_step_norm": float(np.max(step_norms)) if step_norms else 0.0,
        "final_clip_frac": float((cur.abs() >= 1.999).float().mean().item()),
        "trace": drift_pts,
    }


def _job(args):
    cname, stages, probe_envs, splits, seed, init_ep, pw = args
    torch.set_num_threads(1)
    f_env = stages[0]
    x0, y0 = splits[f_env]["x_train"], splits[f_env]["y_train"]
    y_dim = y0.shape[1]

    m_mlp0 = MLPRiskPredictor(76, 160, 108, y_dim); _train_ann(m_mlp0, x0, y0, init_ep, 2e-3, 32, pw, seed); sd_mlp = copy.deepcopy(m_mlp0.state_dict())
    m_gru0 = GRURiskPredictor(76, 64, 64, y_dim);   _train_ann(m_gru0, x0, y0, init_ep, 2e-3, 32, pw, seed); sd_gru = copy.deepcopy(m_gru0.state_dict())
    m_v20 = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct")
    train_offline_init_snn_v2(m_v20, x0, y0, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True); sd_v2 = copy.deepcopy(m_v20.state_dict())

    def _ev_ann(m):
        yts, yps = [], []
        for pe in probe_envs:
            yt, yp = evaluate_stream_ann(m, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
            yts.append(yt.reshape(-1)); yps.append(yp.reshape(-1))
        return np.concatenate(yts), np.concatenate(yps)

    def _ev_snn(m):
        yts, yps = [], []
        for pe in probe_envs:
            yt, yp, _ = evaluate_stream_snn_v2(m, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
            yts.append(yt.reshape(-1)); yps.append(yp.reshape(-1))
        return np.concatenate(yts), np.concatenate(yps)

    out = {}
    for b in (0, 16_384):
        for lbl, cls, a, sd, opt_n, lr in [
            ("MLP_Adam", MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp, "adam", 1.5e-3),
            ("MLP_SGD",  MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp, "sgd",  8e-3),
            ("GRU_Adam", GRURiskPredictor, (76, 64, 64, y_dim),   sd_gru, "adam", 1.5e-3),
            ("GRU_SGD",  GRURiskPredictor, (76, 64, 64, y_dim),   sd_gru, "sgd",  8e-3),
        ]:
            torch.manual_seed(seed)
            m = cls(*a); m.load_state_dict(copy.deepcopy(sd))
            ag = OnlineANNCLAgent(m, mode="online_replay", lr=lr, replay_max_bytes=b, pos_weight=pw, seed=seed, optimizer_name=opt_n)
            out[f"{lbl}|{b}"] = _run_trace(m, ag.adapt_step, lambda m=m: _ev_ann(m), splits, stages)

        for lbl, kw in [
            ("STILL_full",   dict(use_local_rms=True,  plastic_fc1=True)),
            ("STILL_no_RMS", dict(use_local_rms=False, plastic_fc1=True)),
            ("STILL_frz1",   dict(use_local_rms=True,  plastic_fc1=False)),
        ]:
            torch.manual_seed(seed)
            m = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct")
            m.load_state_dict(copy.deepcopy(sd_v2))
            ag = STILLv2OnlineAgent(m, mode="still_v2_full", lr_local=3e-3, replay_max_bytes=b, pos_weight=pw, seed=seed, **kw)
            out[f"{lbl}|{b}"] = _run_trace(m, ag.adapt_step, lambda m=m: _ev_snn(m), splits, stages)
    return cname, seed, out


def main() -> int:
    t0 = time.time()
    splits = load_env_splits(REPO / "results/episodes_v2", ["A", "B", "C", "U"])
    currs = {"ABCA": (["A", "B", "C", "A"], ["A", "B", "C"]), "CBAC": (["C", "B", "A", "C"], ["A", "B", "C"])}
    seeds = list(range(15))
    jobs = [(cn, st, pe, splits, s, 14, 1.5) for cn, (st, pe) in currs.items() for s in seeds]
    print(f"Running weight-drift experiment: {len(jobs)} jobs, 10 workers ...", flush=True)
    raw = {c: {} for c in currs}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for f in as_completed([ex.submit(_job, j) for j in jobs]):
            c, s, res = f.result()
            raw[c][s] = res

    keys = sorted(raw["ABCA"][0].keys())
    summary = {"seeds": seeds, "curricula": list(currs.keys()), "elapsed_sec": round(time.time() - t0, 1), "models": {}}
    print(f"\nDONE in {summary['elapsed_sec']}s")
    print(f"{'Model|Bytes':20s} | {'AUROC':>6} | {'L2Drift':>7} | {'RelDrift':>8} | {'StepNorm':>8} | {'Clip%':>6}")
    for k in keys:
        # Seed-clustered means (n=15)
        sv = lambda fld: [float(np.mean([raw[c][s][k][fld] for c in currs])) for s in seeds]
        # Average trace on ABCA
        tlen = len(raw["ABCA"][0][k]["trace"])
        avg_trace = [
            {
                "step": raw["ABCA"][0][k]["trace"][i]["step"],
                "l2_drift": float(np.mean([raw["ABCA"][s][k]["trace"][i]["l2_drift"] for s in seeds])),
                "rel_drift": float(np.mean([raw["ABCA"][s][k]["trace"][i]["rel_drift"] for s in seeds])),
            }
            for i in range(tlen)
        ]
        summary["models"][k] = {
            "auroc_mean": float(np.mean(sv("final_auroc"))),
            "l2_drift_mean": float(np.mean(sv("final_l2_drift"))),
            "l2_drift_sd": float(np.std(sv("final_l2_drift"), ddof=1)),
            "rel_drift_mean": float(np.mean(sv("final_rel_drift"))),
            "step_norm_mean": float(np.mean(sv("mean_step_norm"))),
            "max_step_norm_mean": float(np.mean(sv("max_step_norm"))),
            "clip_frac_mean": float(np.mean(sv("final_clip_frac"))),
            "abca_trace": avg_trace,
        }
        m = summary["models"][k]
        print(f"{k:20s} | {m['auroc_mean']:6.3f} | {m['l2_drift_mean']:7.2f} | {m['rel_drift_mean']:8.3f} | {m['step_norm_mean']:8.5f} | {m['clip_frac_mean']*100:5.2f}%")

    with open(REPO / "results/optimizer_drift_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
