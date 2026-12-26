#!/usr/bin/env python3
"""Publication-Upgrade Benchmark Suite (Tasks 2, 4, 5).

Four clean, fair, reviewer-driven experiments (all cached per job, resumable):
  A. Fine-grained replay crossover (0 -> 64 KiB) + Adam vs. SGD fair comparison
     WITH complete persistent memory accounting (weights + state + optimizer/meta + replay).
  B. STILL leave-one-out component ablation at 0 B & 16 KiB (n=15 seeds x 3 curricula = 45 runs/pt).
  C. Controlled synthetic non-Markovian crossing-intersection / occlusion / burst-dropout
     benchmark (40-dim raw LiDAR, X1->X2->X3->X1 & X3->X2->X1->X3, n=15 seeds).
  D. Separate inference (predict_step) vs. online-update (adapt_step) latency, spike counts,
     SynOps/MACs, CPU (1-thread) & GPU (RTX 4060 CUDA), and peak RSS profiling.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import pathlib
import resource
import sys
import time

import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor
from still_ml.ann.baselines import MLPRiskPredictor, OnlineANNCLAgent, TCNRiskPredictor, evaluate_stream_ann
from still_ml.common import compute_prediction_metrics, expected_calibration_error
from still_ml.common.stats_rliable import holm_bonferroni, interquartile_mean, stratified_bootstrap_ci
from still_ml.runners.run_level1_ann import load_env_splits
from still_ml.runners.temporal_nav_sim import generate_occluded_splits
from still_ml.snn import (
    STILLv2OnlineAgent,
    STILLv2SpikingPredictor,
    evaluate_stream_snn_v2,
    train_offline_init_snn_v2,
)

# Dense fine-grained ladder right around the observed crossover!
CROSSOVER_BYTES = [0, 1024, 2048, 4096, 6144, 8192, 12288, 16384, 24576, 32768, 49152, 65536]
CURRICULA_76 = {
    "ABCA":   (["A", "B", "C", "A"],           ["A", "B", "C"]),
    "CBAC":   (["C", "B", "A", "C"],           ["A", "B", "C"]),
    "ABCBCA": (["A", "B", "C", "B", "C", "A"], ["A", "B", "C"]),
}
CURRICULA_CROSS = {
    "X1231": (["X1", "X2", "X3", "X1"], ["X1", "X2", "X3"]),
    "X3213": (["X3", "X2", "X1", "X3"], ["X1", "X2", "X3"]),
}


def _train_ann(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, lr: float, bs: int, pw: float, seed: int) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.full((model.output_dim,), float(pw)))
    n = x.shape[0]
    is_tcn = isinstance(model, TCNRiskPredictor)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            bx = torch.as_tensor(x[idx], dtype=torch.float32)
            by = torch.as_tensor(y[idx], dtype=torch.float32)
            logits, _ = model(bx.unsqueeze(1).expand(-1, model.window, -1), None) if is_tcn else model(bx, None)
            loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _eval_ann(model: nn.Module, splits: dict, probe_envs: list[str]) -> dict:
    yts, yps = [], []
    for pe in probe_envs:
        yt, yp = evaluate_stream_ann(model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
        yts.append(yt); yps.append(yp)
    yt_a = np.concatenate([a.reshape(-1) for a in yts])
    yp_a = np.concatenate([a.reshape(-1) for a in yps])
    pm = compute_prediction_metrics(yt_a, yp_a)
    return {"auroc": float(pm["auroc"]), "brier": float(pm["brier"]), "ece": float(expected_calibration_error(yt_a, yp_a))}


def _eval_snn(model: STILLv2SpikingPredictor, splits: dict, probe_envs: list[str]) -> dict:
    yts, yps, sps = [], [], []
    for pe in probe_envs:
        yt, yp, ops = evaluate_stream_snn_v2(model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
        yts.append(yt); yps.append(yp); sps.append(ops["spike_layer_sparsity"])
    yt_a = np.concatenate([a.reshape(-1) for a in yts])
    yp_a = np.concatenate([a.reshape(-1) for a in yps])
    pm = compute_prediction_metrics(yt_a, yp_a)
    return {
        "auroc": float(pm["auroc"]),
        "brier": float(pm["brier"]),
        "ece": float(expected_calibration_error(yt_a, yp_a)),
        "spike_sparsity": float(np.mean(sps)),
    }


def _run_ann_cl(cls, args, sd, splits, stages, probe_envs, rep_b, opt_name, lr, pw, seed) -> dict:
    torch.manual_seed(seed)
    m = cls(*args)
    m.load_state_dict(copy.deepcopy(sd))
    ag = OnlineANNCLAgent(m, mode="online_replay", lr=lr, replay_max_bytes=rep_b, pos_weight=pw, seed=seed, optimizer_name=opt_name)
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            ag.adapt_step(xs[i], ys[i])
    res = _eval_ann(ag.model, splits, probe_envs)
    res["mem"] = ag.total_memory_bytes(include_optimizer=True)
    return res


def _run_snn_cl(x_dim, y_dim, sd, splits, stages, probe_envs, rep_b, pw, seed, **kw) -> dict:
    torch.manual_seed(seed)
    kwta = kw.pop("kwta_frac", 0.0)
    m = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=kwta)
    m.load_state_dict(copy.deepcopy(sd))
    ag = STILLv2OnlineAgent(m, replay_max_bytes=rep_b, pos_weight=pw, seed=seed, **kw)
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            ag.adapt_step(xs[i], ys[i])
    res = _eval_snn(ag.model, splits, probe_envs)
    res["mem"] = ag.total_memory_bytes()
    return res


def _run_job_76(args_tuple):
    cname, stages, probe_envs, splits, seed, init_ep, pw, cache_str = args_tuple
    cpath = pathlib.Path(cache_str)
    if cpath.exists():
        return cname, seed, json.load(open(cpath))

    torch.set_num_threads(1)
    f_env = stages[0]
    x0, y0 = splits[f_env]["x_train"], splits[f_env]["y_train"]
    y_dim = y0.shape[1]

    m_mlp0 = MLPRiskPredictor(76, 160, 108, y_dim)
    _train_ann(m_mlp0, x0, y0, init_ep, 2e-3, 32, pw, seed)
    sd_mlp = copy.deepcopy(m_mlp0.state_dict())

    m_gru0 = GRURiskPredictor(76, 64, 64, y_dim)
    _train_ann(m_gru0, x0, y0, init_ep, 2e-3, 32, pw, seed)
    sd_gru = copy.deepcopy(m_gru0.state_dict())

    m_v20 = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.0)
    train_offline_init_snn_v2(m_v20, x0, y0, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
    sd_v2 = copy.deepcopy(m_v20.state_dict())

    # Offline inits for -TMC and +kWTA_0.35 ablations
    m_notmc = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.0)
    train_offline_init_snn_v2(m_notmc, x0, y0, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=False)
    sd_notmc = copy.deepcopy(m_notmc.state_dict())

    m_kw = STILLv2SpikingPredictor(76, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.35)
    train_offline_init_snn_v2(m_kw, x0, y0, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
    sd_kw = copy.deepcopy(m_kw.state_dict())

    out = {"crossover": {}, "loo_ablation": {}}

    # Exp A: Fine-grained crossover + Adam vs. SGD (0 B optimizer state!)
    for b in CROSSOVER_BYTES:
        out["crossover"][f"MLP_Adam|{b}"] = _run_ann_cl(MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp, splits, stages, probe_envs, b, "adam", 1.5e-3, pw, seed)
        out["crossover"][f"MLP_SGD|{b}"]  = _run_ann_cl(MLPRiskPredictor, (76, 160, 108, y_dim), sd_mlp, splits, stages, probe_envs, b, "sgd",  8e-3,   pw, seed)
        out["crossover"][f"GRU_Adam|{b}"] = _run_ann_cl(GRURiskPredictor, (76, 64, 64, y_dim),   sd_gru, splits, stages, probe_envs, b, "adam", 1.5e-3, pw, seed)
        out["crossover"][f"GRU_SGD|{b}"]  = _run_ann_cl(GRURiskPredictor, (76, 64, 64, y_dim),   sd_gru, splits, stages, probe_envs, b, "sgd",  8e-3,   pw, seed)
        out["crossover"][f"STILL_full|{b}"] = _run_snn_cl(76, y_dim, sd_v2, splits, stages, probe_envs, b, pw, seed, mode="still_v2_full")
        out["crossover"][f"STILL_frz1|{b}"] = _run_snn_cl(76, y_dim, sd_v2, splits, stages, probe_envs, b, pw, seed, mode="still_v2_full", plastic_fc1=False)

    # Exp B: Leave-one-out component ablation at 0 B & 16 KiB
    loo_specs = [
        ("Full",          sd_v2,    dict(mode="still_v2_full")),
        ("No_OTTT_trace", sd_v2,    dict(mode="still_v2_full", trace_decay=0.0)),
        ("No_Meta",       sd_v2,    dict(mode="still_v2_full", use_metaplasticity=False)),
        ("No_AGMP",       sd_v2,    dict(mode="still_v2_full", use_astrocyte_gate=False)),
        ("No_RMS",        sd_v2,    dict(mode="still_v2_full", use_local_rms=False)),
        ("No_plastic_fc1",sd_v2,    dict(mode="still_v2_full", plastic_fc1=False)),
        ("Plus_kWTA_35",  sd_kw,    dict(mode="still_v2_full", kwta_frac=0.35)),
        ("No_TMC_init",   sd_notmc, dict(mode="still_v2_full")),
    ]
    for b in (0, 16_384):
        for lbl, sd_u, kw in loo_specs:
            if lbl == "Full":
                out["loo_ablation"][f"{lbl}|{b}"] = out["crossover"][f"STILL_full|{b}"]
            elif lbl == "No_plastic_fc1":
                out["loo_ablation"][f"{lbl}|{b}"] = out["crossover"][f"STILL_frz1|{b}"]
            else:
                out["loo_ablation"][f"{lbl}|{b}"] = _run_snn_cl(76, y_dim, sd_u, splits, stages, probe_envs, b, pw, seed, **kw)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    with open(cpath, "w") as f:
        json.dump(out, f)
    return cname, seed, out


def _run_job_cross(args_tuple):
    cname, stages, probe_envs, seed, init_ep, pw, cache_str = args_tuple
    cpath = pathlib.Path(cache_str)
    if cpath.exists():
        return cname, seed, json.load(open(cpath))

    torch.set_num_threads(1)
    splits = generate_occluded_splits(seed=100 + seed)
    f_env = stages[0]
    x0, y0 = splits[f_env]["x_train"], splits[f_env]["y_train"]
    y_dim = y0.shape[1]

    m_mlp0 = MLPRiskPredictor(40, 160, 108, y_dim); _train_ann(m_mlp0, x0, y0, init_ep, 2e-3, 32, pw, seed); sd_mlp = copy.deepcopy(m_mlp0.state_dict())
    m_gru0 = GRURiskPredictor(40, 64, 64, y_dim);   _train_ann(m_gru0, x0, y0, init_ep, 2e-3, 32, pw, seed); sd_gru = copy.deepcopy(m_gru0.state_dict())
    m_tcn0 = TCNRiskPredictor(40, 64, 3, 5, y_dim); _train_ann(m_tcn0, x0, y0, init_ep, 2e-3, 32, pw, seed); sd_tcn = copy.deepcopy(m_tcn0.state_dict())
    m_v20 = STILLv2SpikingPredictor(40, 160, 108, y_dim, timesteps=4, encoding="direct")
    train_offline_init_snn_v2(m_v20, x0, y0, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True); sd_v2 = copy.deepcopy(m_v20.state_dict())

    out = {}
    if cname == "X1231":
        xa = np.concatenate([splits[e]["x_train"] for e in ("X1", "X2", "X3")], axis=0)
        ya = np.concatenate([splits[e]["y_train"] for e in ("X1", "X2", "X3")], axis=0)
        mj_m = MLPRiskPredictor(40, 160, 108, y_dim); _train_ann(mj_m, xa, ya, init_ep, 2e-3, 32, pw, seed); out["MLP_Joint|0"] = _eval_ann(mj_m, splits, probe_envs)
        mj_g = GRURiskPredictor(40, 64, 64, y_dim);   _train_ann(mj_g, xa, ya, init_ep, 2e-3, 32, pw, seed); out["GRU_Joint|0"] = _eval_ann(mj_g, splits, probe_envs)
        mj_s = STILLv2SpikingPredictor(40, 160, 108, y_dim, timesteps=4, encoding="direct")
        train_offline_init_snn_v2(mj_s, xa, ya, init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True); out["STILL_Joint|0"] = _eval_snn(mj_s, splits, probe_envs)

    for b in (0, 16_384, 65_536):
        out[f"MLP_Adam|{b}"]   = _run_ann_cl(MLPRiskPredictor, (40, 160, 108, y_dim), sd_mlp, splits, stages, probe_envs, b, "adam", 1.5e-3, pw, seed)
        out[f"GRU_Adam|{b}"]   = _run_ann_cl(GRURiskPredictor, (40, 64, 64, y_dim),   sd_gru, splits, stages, probe_envs, b, "adam", 1.5e-3, pw, seed)
        out[f"TCN_Adam|{b}"]   = _run_ann_cl(TCNRiskPredictor, (40, 64, 3, 5, y_dim), sd_tcn, splits, stages, probe_envs, b, "adam", 1.5e-3, pw, seed)
        out[f"STILL_full|{b}"] = _run_snn_cl(40, y_dim, sd_v2, splits, stages, probe_envs, b, pw, seed, mode="still_v2_full")
        out[f"STILL_frz1|{b}"] = _run_snn_cl(40, y_dim, sd_v2, splits, stages, probe_envs, b, pw, seed, mode="still_v2_full", plastic_fc1=False)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    with open(cpath, "w") as f:
        json.dump(out, f)
    return cname, seed, out


def _profile_separated_latency() -> dict:
    """Measure INFERENCE (predict_step) and ONLINE UPDATE (adapt_step) separately on CPU & GPU."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    x_np = rng.normal(0.0, 0.5, size=(76,)).astype(np.float32)
    y_np = (rng.random(36) > 0.85).astype(np.float32)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    prof = {"peak_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0), "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), "devices": {}}

    for dev in devices:
        dev_res = {}
        agents = [
            ("MLP (Adam, ER 16K)", OnlineANNCLAgent(MLPRiskPredictor(76, 160, 108, 36), mode="online_replay", device=dev, replay_max_bytes=16_384, optimizer_name="adam")),
            ("MLP (SGD, ER 16K)",  OnlineANNCLAgent(MLPRiskPredictor(76, 160, 108, 36), mode="online_replay", device=dev, replay_max_bytes=16_384, optimizer_name="sgd")),
            ("GRU (Adam, ER 16K)", OnlineANNCLAgent(GRURiskPredictor(76, 64, 64, 36),   mode="online_replay", device=dev, replay_max_bytes=16_384, optimizer_name="adam")),
            ("TCN (Adam, ER 16K)", OnlineANNCLAgent(TCNRiskPredictor(76, 64, 3, 5, 36), mode="online_replay", device=dev, replay_max_bytes=16_384, optimizer_name="adam")),
            ("STILL (OTTT+Meta+AGMP, 16K)", STILLv2OnlineAgent(STILLv2SpikingPredictor(76, 160, 108, 36, timesteps=4, encoding="direct"), mode="still_v2_full", device=dev, replay_max_bytes=16_384)),
        ]
        for lbl, ag in agents:
            # Pre-fill replay buffer so adapt_step measures steady-state replay + update
            for _ in range(25):
                ag.adapt_step(x_np, y_np)
            # Warmup
            for _ in range(40):
                ag.predict_step(x_np)
            if dev == "cuda":
                torch.cuda.synchronize()
            t_inf = []
            for _ in range(400):
                t0 = time.perf_counter()
                ag.predict_step(x_np)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_inf.append((time.perf_counter() - t0) * 1000.0)
            t_upd = []
            for _ in range(300):
                t0 = time.perf_counter()
                ag.adapt_step(x_np, y_np)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t_upd.append((time.perf_counter() - t0) * 1000.0)
            mem = ag.total_memory_bytes(include_optimizer=True) if isinstance(ag, OnlineANNCLAgent) else ag.total_memory_bytes()
            ip50, ip95, ip99 = np.percentile(t_inf, [50, 95, 99])
            up50, up95, up99 = np.percentile(t_upd, [50, 95, 99])
            dev_res[lbl] = {
                "infer_p50_ms": float(ip50), "infer_p95_ms": float(ip95), "infer_p99_ms": float(ip99),
                "infer_hz": float(1000.0 / max(np.mean(t_inf), 1e-6)),
                "update_p50_ms": float(up50), "update_p95_ms": float(up95), "update_p99_ms": float(up99),
                "update_hz": float(1000.0 / max(np.mean(t_upd), 1e-6)),
                "mem_weights_b": int(mem["weights_bytes"]),
                "mem_state_b": int(mem["state_bytes"]),
                "mem_opt_or_meta_b": int(mem.get("optimizer_bytes", mem.get("metadata_bytes", 0))),
                "mem_replay_b": int(mem["replay_bytes"]),
                "mem_total_persistent_b": int(mem.get("total_persistent_bytes", mem["total_bytes"])),
            }
        prof["devices"][dev] = dev_res
    return prof


def _agg_map(raw_by_curr: dict, currs: list[str], seeds: list[int], section: str | None, metric: str = "auroc") -> dict:
    def _get(d):
        return d if section is None else d[section]
    keys = sorted({k for c in currs for s in seeds if s in raw_by_curr[c] for k in _get(raw_by_curr[c][s]).keys()})
    res = {}
    for k in keys:
        vcs = [c for c in currs if all(s in raw_by_curr[c] and k in _get(raw_by_curr[c][s]) and metric in _get(raw_by_curr[c][s])[k] for s in seeds)]
        if not vcs:
            continue
        strata = {c: [float(_get(raw_by_curr[c][s])[k][metric]) for s in seeds] for c in vcs}
        flat = [v for vals in strata.values() for v in vals]
        pt, lo, hi = stratified_bootstrap_ci(strata, stat_fn=interquartile_mean, n_boot=10_000, alpha=0.05, seed=0)
        res[k] = {"iqm": float(pt), "lo": float(lo), "hi": float(hi), "mean": float(np.mean(flat)), "n": len(flat)}
    return res


def _holm_map(raw_by_curr: dict, currs: list[str], seeds: list[int], section: str | None, pairs: list[tuple[str, str]], metric: str = "auroc") -> list[dict]:
    def _get(d):
        return d if section is None else d[section]
    entries, raw_p = [], {}
    for a, b in pairs:
        va, vb = [], []
        for c in currs:
            for s in seeds:
                if s in raw_by_curr[c]:
                    dd = _get(raw_by_curr[c][s])
                    if a in dd and b in dd:
                        va.append(dd[a][metric]); vb.append(dd[b][metric])
        if len(va) < 2:
            continue
        da = np.asarray(va) - np.asarray(vb)
        p = 1.0 if np.allclose(da, 0.0) else float(wilcoxon(va, vb).pvalue)
        key = f"{a}__vs__{b}"
        raw_p[key] = p
        entries.append({"key": key, "a": a, "b": b, "n": len(va), "diff_mean": float(np.mean(da)), "p_raw": p})
    adj = holm_bonferroni(raw_p) if raw_p else {}
    for e in entries:
        e["p_holm"] = float(adj.get(e["key"], e["p_raw"]))
        del e["key"]
    return entries


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep-dir", default="results/episodes_v2")
    ap.add_argument("--cache-dir", default="results/_pub_upgrade_cache")
    ap.add_argument("--out", default="results/pub_upgrade_summary.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    ap.add_argument("--init-epochs", type=int, default=14)
    ap.add_argument("--pos-weight", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    cache_dir = REPO_ROOT / args.cache_dir
    splits76 = load_env_splits(REPO_ROOT / args.ep_dir, ["A", "B", "C", "U"])
    t0 = time.time()

    # Run 76-dim crossover + LOO ablation jobs
    jobs76 = [
        (cname, st, pe, splits76, s, args.init_epochs, args.pos_weight, str(cache_dir / f"j76_{cname}_s{s}.json"))
        for cname, (st, pe) in CURRICULA_76.items()
        for s in args.seeds
    ]
    print(f"[1/3] Running {len(jobs76)} crossover+LOO jobs ({args.workers} workers) ...", flush=True)
    raw76 = {c: {} for c in CURRICULA_76}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job_76, j) for j in jobs76]
        for f in as_completed(futs):
            c, s, res = f.result()
            raw76[c][s] = res
            done += 1
            if done % 10 == 0 or done == len(jobs76):
                print(f"  76d [{done}/{len(jobs76)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Run non-Markovian crossing-intersection occluded benchmark
    jobs_x = [
        (cname, st, pe, s, args.init_epochs, args.pos_weight, str(cache_dir / f"jx_{cname}_s{s}.json"))
        for cname, (st, pe) in CURRICULA_CROSS.items()
        for s in args.seeds
    ]
    print(f"[2/3] Running {len(jobs_x)} occluded-intersection temporal jobs ({args.workers} workers) ...", flush=True)
    raw_x = {c: {} for c in CURRICULA_CROSS}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_job_cross, j) for j in jobs_x]
        for f in as_completed(futs):
            c, s, res = f.result()
            raw_x[c][s] = res
            done += 1
            if done % 10 == 0 or done == len(jobs_x):
                print(f"  cross [{done}/{len(jobs_x)}] elapsed={time.time()-t0:.1f}s", flush=True)

    # Separated inference vs online-update latency on CPU & GPU
    print("[3/3] Profiling separated inference vs. online-update latency (CPU + CUDA) ...", flush=True)
    latency_prof = _profile_separated_latency()

    currs76 = list(CURRICULA_76.keys())
    currs_x = list(CURRICULA_CROSS.keys())
    xover_pairs = []
    for b in (0, 2048, 4096, 6144, 8192, 12288, 16384, 32768, 65536):
        xover_pairs.extend([
            (f"STILL_full|{b}", f"MLP_Adam|{b}"),
            (f"STILL_full|{b}", f"MLP_SGD|{b}"),
            (f"STILL_full|{b}", f"GRU_Adam|{b}"),
            (f"STILL_full|{b}", f"GRU_SGD|{b}"),
            (f"STILL_frz1|{b}", f"MLP_SGD|{b}"),
        ])
    loo_pairs = [
        (f"{m}|{b}", f"Full|{b}")
        for b in (0, 16_384)
        for m in ("No_OTTT_trace", "No_Meta", "No_AGMP", "No_RMS", "No_plastic_fc1", "Plus_kWTA_35", "No_TMC_init")
    ]
    cross_pairs = [
        (f"STILL_full|{b}", f"MLP_Adam|{b}") for b in (0, 16_384, 65_536)
    ] + [
        (f"STILL_full|{b}", f"GRU_Adam|{b}") for b in (0, 16_384, 65_536)
    ] + [
        (f"STILL_full|{b}", f"TCN_Adam|{b}") for b in (0, 16_384, 65_536)
    ]

    # Persistent memory reference table (at 0 B replay, 76-dim)
    sample_s0 = raw76["ABCA"][args.seeds[0]]["crossover"]
    mem_table_0b = {m: sample_s0[f"{m}|0"]["mem"] for m in ("MLP_Adam", "MLP_SGD", "GRU_Adam", "GRU_SGD", "STILL_full", "STILL_frz1")}

    summary = {
        "seeds": args.seeds,
        "crossover_bytes": CROSSOVER_BYTES,
        "elapsed_sec": round(time.time() - t0, 2),
        "persistent_memory_0b": mem_table_0b,
        "crossover_auroc": _agg_map(raw76, currs76, args.seeds, "crossover", "auroc"),
        "crossover_brier": _agg_map(raw76, currs76, args.seeds, "crossover", "brier"),
        "loo_auroc": _agg_map(raw76, currs76, args.seeds, "loo_ablation", "auroc"),
        "loo_brier": _agg_map(raw76, currs76, args.seeds, "loo_ablation", "brier"),
        "occluded_cross_auroc": _agg_map(raw_x, currs_x, args.seeds, None, "auroc"),
        "occluded_cross_brier": _agg_map(raw_x, currs_x, args.seeds, None, "brier"),
        "holm_crossover": _holm_map(raw76, currs76, args.seeds, "crossover", xover_pairs),
        "holm_loo": _holm_map(raw76, currs76, args.seeds, "loo_ablation", loo_pairs),
        "holm_occluded_cross": _holm_map(raw_x, currs_x, args.seeds, None, cross_pairs),
        "latency_separated": latency_prof,
    }

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDONE in {summary['elapsed_sec']:.1f}s -> {out_path}")
    print("\n=== CROSSOVER (IQM AUROC, n=45) ===")
    for b in CROSSOVER_BYTES:
        print(f"  {b:6d} B | MLP_A={summary['crossover_auroc'][f'MLP_Adam|{b}']['iqm']:.3f} MLP_S={summary['crossover_auroc'][f'MLP_SGD|{b}']['iqm']:.3f} | GRU_A={summary['crossover_auroc'][f'GRU_Adam|{b}']['iqm']:.3f} GRU_S={summary['crossover_auroc'][f'GRU_SGD|{b}']['iqm']:.3f} | STILL={summary['crossover_auroc'][f'STILL_full|{b}']['iqm']:.3f} FRZ={summary['crossover_auroc'][f'STILL_frz1|{b}']['iqm']:.3f}")
    print("\n=== LOO ABLATION (0 B & 16 KiB) ===")
    for lbl in ("Full", "No_OTTT_trace", "No_Meta", "No_AGMP", "No_RMS", "No_plastic_fc1", "Plus_kWTA_35", "No_TMC_init"):
        print(f"  {lbl:15s} | 0B={summary['loo_auroc'][f'{lbl}|0']['iqm']:.3f} | 16K={summary['loo_auroc'][f'{lbl}|16384']['iqm']:.3f}")
    print("\n=== OCCLUDED INTERSECTION (40d non-Markovian) ===")
    for jm in ("MLP_Joint|0", "GRU_Joint|0", "STILL_Joint|0"):
        if jm in summary["occluded_cross_auroc"]:
            print(f"  {jm:15s}: {summary['occluded_cross_auroc'][jm]['iqm']:.3f}")
    for b in (0, 16_384, 65_536):
        print(f"  {b:6d} B | MLP={summary['occluded_cross_auroc'][f'MLP_Adam|{b}']['iqm']:.3f} GRU={summary['occluded_cross_auroc'][f'GRU_Adam|{b}']['iqm']:.3f} TCN={summary['occluded_cross_auroc'][f'TCN_Adam|{b}']['iqm']:.3f} STILL={summary['occluded_cross_auroc'][f'STILL_full|{b}']['iqm']:.3f} FRZ={summary['occluded_cross_auroc'][f'STILL_frz1|{b}']['iqm']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
