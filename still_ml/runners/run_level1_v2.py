#!/usr/bin/env python3
"""Statistically powered Level-1 Benchmark: GRU vs STILL v1 vs STILL v2 (n=15 seeds + Memory Pareto).

Evaluates three task-boundary-free curricula on the upgraded physics datasets:
  - ABCA   : Clean -> Dynamic -> Noisy -> Clean
  - CBAC   : Noisy -> Dynamic -> Clean -> Noisy (reversed)
  - ABCBCA : Multi-cycle continual adaptation & forgetting stress test

No artificial memory ceiling: every byte (weights + states + traces + RMS + metaplasticity
+ feedback matrices + replay) is tracked transparently and plotted on Accuracy/Brier vs Memory curves.

Also prints:
  - Paired Wilcoxon signed-rank tests across n=15 seeds
  - Modeled 45 nm Horowitz energy (Algorithm Track ONLY; 'System Track: not reported')
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import os
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor, OnlineGRUAgent
from still_ml.ann.gru import evaluate_stream_gru
from still_ml.common import (
    HOROWITZ_45NM_PJ,
    compute_cl_metrics,
    compute_prediction_metrics,
    expected_calibration_error,
    model_layer_energy,
)
from still_ml.runners.run_level1_ann import load_env_splits, train_offline_init
from still_ml.runners.run_level1_compare import train_offline_init_snn
from still_ml.snn import (
    STILLOnlineAgent,
    STILLSpikingPredictor,
    STILLv2OnlineAgent,
    STILLv2SpikingPredictor,
    evaluate_stream_snn,
    evaluate_stream_snn_v2,
    train_offline_init_snn_v2,
)


def _safe_wilcoxon(a: list[float], b: list[float]) -> dict[str, float]:
    aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    diff = aa - bb
    if len(diff) < 2:
        return {"n": len(diff), "diff": float(diff.mean()) if len(diff) else 0.0, "p": float("nan")}
    if np.allclose(diff, 0.0):
        return {"n": len(diff), "diff": 0.0, "p": 1.0}
    try:
        r = wilcoxon(aa, bb)
        return {"n": len(diff), "diff": float(diff.mean()), "p": float(r.pvalue)}
    except ValueError:
        return {"n": len(diff), "diff": float(diff.mean()), "p": float("nan")}


def _eval_preds(yt: np.ndarray, yp: np.ndarray) -> dict[str, float]:
    pm = compute_prediction_metrics(yt.reshape(-1), yp.reshape(-1))
    ece = expected_calibration_error(yt.reshape(-1), yp.reshape(-1))
    return {"auroc": pm["auroc"], "auprc": pm["auprc"], "brier": pm["brier"], "ece": float(ece)}


def _run_gru(spec: dict, stages: list[str], probe_envs: list[str], splits: dict, init_sd: dict, seed: int, pos_w: float) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_dim = splits[stages[0]]["x_train"].shape[1]
    y_dim = splits[stages[0]]["y_train"].shape[1]
    model = GRURiskPredictor(x_dim, 64, 64, y_dim)
    model.load_state_dict(copy.deepcopy(init_sd))
    agent = OnlineGRUAgent(
        model, mode=spec["mode"], device="cpu", lr=spec.get("lr", 1.5e-3),
        replay_max_bytes=max(spec.get("replay_bytes", 0), 460) if spec["mode"] in ("online_replay", "online_replay_gated") else 460,
        pos_weight=pos_w, seed=seed,
    )
    if spec.get("replay_bytes", 0) == 0 and spec["mode"] in ("online_replay", "online_replay_gated"):
        agent.replay = None

    brier_mat, auroc_mat, ece_mat, auprc_mat = [], [], [], []
    lat = []
    # Stage-wise online exposure (zero task IDs, zero resets!)
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            lat.append((time.perf_counter() - t0) * 1000.0)
            agent.adapt_step(xs[i], ys[i])
        br_row, au_row, ec_row, ap_row = [], [], [], []
        for pe in probe_envs:
            yt, yp = evaluate_stream_gru(agent.model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"], "cpu")
            m = _eval_preds(yt, yp)
            br_row.append(m["brier"]); au_row.append(m["auroc"]); ec_row.append(m["ece"]); ap_row.append(m["auprc"])
        brier_mat.append(br_row); auroc_mat.append(au_row); ece_mat.append(ec_row); auprc_mat.append(ap_row)

    yt_u, yp_u = evaluate_stream_gru(agent.model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"], "cpu")
    mu = _eval_preds(yt_u, yp_u)
    return _pack_result(
        "GRU", model.count_params(), agent.total_memory_bytes()["total_bytes"],
        brier_mat, auroc_mat, auprc_mat, ece_mat, probe_envs, stages, mu,
        lat, 0.0, 0.0, float(model.estimate_macs_per_step()), 0.0,
    )


def _run_snn_v1(spec: dict, stages: list[str], probe_envs: list[str], splits: dict, init_sd: dict, seed: int, pos_w: float) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_dim = splits[stages[0]]["x_train"].shape[1]
    y_dim = splits[stages[0]]["y_train"].shape[1]
    model = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
    model.load_state_dict(copy.deepcopy(init_sd))
    rep_b = spec.get("replay_bytes", 0)
    agent = STILLOnlineAgent(
        model, mode=spec["mode"], device="cpu", lr_local=4e-3,
        replay_max_bytes=max(rep_b, 460), pos_weight=pos_w,
        use_homeostasis=spec.get("homeo", False), seed=seed,
    )
    if rep_b == 0 and agent.replay is not None:
        agent.replay = None

    brier_mat, auroc_mat, ece_mat, auprc_mat = [], [], [], []
    lat, sops, spars = [], [], []
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            lat.append((time.perf_counter() - t0) * 1000.0)
            agent.adapt_step(xs[i], ys[i])
        br_row, au_row, ec_row, ap_row = [], [], [], []
        for pe in probe_envs:
            yt, yp, ops = evaluate_stream_snn(agent.model, splits[pe]["x_eval"], splits[pe]["y_eval"], "cpu")
            m = _eval_preds(yt, yp)
            br_row.append(m["brier"]); au_row.append(m["auroc"]); ec_row.append(m["ece"]); ap_row.append(m["auprc"])
            sops.append(ops["active_sops"]); spars.append(ops["activation_sparsity"])
        brier_mat.append(br_row); auroc_mat.append(au_row); ece_mat.append(ec_row); auprc_mat.append(ap_row)

    yt_u, yp_u, ops_u = evaluate_stream_snn(agent.model, splits["U"]["x_eval"], splits["U"]["y_eval"], "cpu")
    mu = _eval_preds(yt_u, yp_u)
    return _pack_result(
        "SNN_v1", model.count_params(), agent.total_memory_bytes()["total_bytes"],
        brier_mat, auroc_mat, auprc_mat, ece_mat, probe_envs, stages, mu,
        lat, float(np.mean(spars)), float(np.mean(spars)), 0.0, float(np.mean(sops)),
    )


def _run_snn_v2(spec: dict, stages: list[str], probe_envs: list[str], splits: dict, init_sd: dict, seed: int, pos_w: float) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_dim = splits[stages[0]]["x_train"].shape[1]
    y_dim = splits[stages[0]]["y_train"].shape[1]
    model = STILLv2SpikingPredictor(
        x_dim, 160, 108, y_dim,
        timesteps=spec.get("T", 4),
        encoding=spec.get("encoding", "direct"),
        kwta_frac=spec.get("kwta", 0.0),
    )
    model.load_state_dict(copy.deepcopy(init_sd))
    rep_b = spec.get("replay_bytes", 0)
    agent = STILLv2OnlineAgent(
        model,
        mode=spec["mode"],
        device="cpu",
        lr_local=spec.get("lr", 3e-3),
        replay_max_bytes=rep_b,
        pos_weight=pos_w,
        plastic_fc1=spec.get("plastic_fc1", True),
        feedback_mode=spec.get("fb", "symmetric"),
        use_metaplasticity=spec.get("meta", False),
        meta_strength=spec.get("meta_strength", 0.65),
        use_astrocyte_gate=spec.get("agmp", False),
        use_local_rms=spec.get("rms", True),
        use_homeostasis=spec.get("homeo", False),
        g_min=spec.get("g_min", 0.35),
        seed=seed,
    )

    brier_mat, auroc_mat, ece_mat, auprc_mat = [], [], [], []
    lat, sops, spars, spk_spars = [], [], [], []
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        ep_st = set(splits[st]["ep_train"].tolist())
        for i in range(len(xs)):
            if i in ep_st:
                agent.reset_stream_state()
            t0 = time.perf_counter()
            agent.predict_step(xs[i])
            lat.append((time.perf_counter() - t0) * 1000.0)
            agent.adapt_step(xs[i], ys[i])
        br_row, au_row, ec_row, ap_row = [], [], [], []
        for pe in probe_envs:
            yt, yp, ops = evaluate_stream_snn_v2(agent.model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"], "cpu")
            m = _eval_preds(yt, yp)
            br_row.append(m["brier"]); au_row.append(m["auroc"]); ec_row.append(m["ece"]); ap_row.append(m["auprc"])
            sops.append(ops["active_sops"]); spars.append(ops["activation_sparsity"]); spk_spars.append(ops["spike_layer_sparsity"])
        brier_mat.append(br_row); auroc_mat.append(au_row); ece_mat.append(ec_row); auprc_mat.append(ap_row)

    yt_u, yp_u, ops_u = evaluate_stream_snn_v2(agent.model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"], "cpu")
    mu = _eval_preds(yt_u, yp_u)
    return _pack_result(
        "SNN_v2", model.count_params(), agent.total_memory_bytes()["total_bytes"],
        brier_mat, auroc_mat, auprc_mat, ece_mat, probe_envs, stages, mu,
        lat, float(np.mean(spars)), float(np.mean(spk_spars)), 0.0, float(np.mean(sops)),
    )


def _pack_result(family, params, total_bytes, brier_mat, auroc_mat, auprc_mat, ece_mat, probe_envs, stages, mu, lat, spars, spk_spars, macs, sops):
    bm = np.asarray(brier_mat)
    am = np.asarray(auroc_mat)
    em = np.asarray(ece_mat)
    pm = np.asarray(auprc_mat)
    # Standard KxK matrix on unique tasks' first learning stages, PLUS true end-of-curriculum BWT
    k = len(probe_envs)
    cl_brier = compute_cl_metrics(-bm[:k, :k])
    cl_auroc = compute_cl_metrics(am[:k, :k])
    # End-of-curriculum BWT relative to right after each unique env was first learned
    end_bwt_brier = float(np.mean([(-bm[-1, j]) - (-bm[j, j]) for j in range(k - 1)])) if k > 1 else 0.0
    end_bwt_auroc = float(np.mean([am[-1, j] - am[j, j] for j in range(k - 1)])) if k > 1 else 0.0
    ret_brier = float(bm[-1, 0])
    return {
        "family": family,
        "params": int(params),
        "total_bytes": int(total_bytes),
        "auroc_aa": float(am[-1].mean()),
        "auprc_aa": float(pm[-1].mean()),
        "brier_aa": float(bm[-1].mean()),
        "ece_aa": float(em[-1].mean()),
        "brier_bwt": end_bwt_brier,
        "auroc_bwt": end_bwt_auroc,
        "brier_bwt_k": float(cl_brier["bwt"]),
        "ret_brier": ret_brier,
        "unseen_u_auroc": float(mu["auroc"]),
        "unseen_u_brier": float(mu["brier"]),
        "sparsity": float(spars),
        "spike_layer_sparsity": float(spk_spars),
        "lat_p50_ms": float(np.percentile(lat, 50)) if lat else 0.0,
        "lat_p99_ms": float(np.percentile(lat, 99)) if lat else 0.0,
        "macs": float(macs),
        "sops": float(sops),
    }


def _run_one_seed(args_tuple):
    """Worker executed in its own process with num_threads=1 for massive linear multi-core speedup."""
    cname, stages, probe_envs, splits, specs, seed, init_epochs, pos_weight = args_tuple
    torch.set_num_threads(1)
    first_env = stages[0]
    x_dim = splits[first_env]["x_train"].shape[1]
    y_dim = splits[first_env]["y_train"].shape[1]

    m_gru = GRURiskPredictor(x_dim, 64, 64, y_dim)
    train_offline_init(m_gru, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed)
    sd_gru = copy.deepcopy(m_gru.state_dict())

    m_v1 = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
    train_offline_init_snn(m_v1, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed)
    sd_v1 = copy.deepcopy(m_v1.state_dict())

    m_v2_d4 = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct")
    train_offline_init_snn_v2(m_v2_d4, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed, use_tmc=True)
    sd_v2_d4 = copy.deepcopy(m_v2_d4.state_dict())

    m_v2_k4 = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct", kwta_frac=0.35)
    train_offline_init_snn_v2(m_v2_k4, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed, use_tmc=True)
    sd_v2_k4 = copy.deepcopy(m_v2_k4.state_dict())

    m_v2_dr = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="delta_rate")
    train_offline_init_snn_v2(m_v2_dr, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed, use_tmc=True)
    sd_v2_dr = copy.deepcopy(m_v2_dr.state_dict())

    m_v2_d8 = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="direct")
    train_offline_init_snn_v2(m_v2_d8, splits[first_env]["x_train"], splits[first_env]["y_train"], init_epochs, 2e-3, 32, pos_weight, "cpu", seed, use_tmc=True)
    sd_v2_d8 = copy.deepcopy(m_v2_d8.state_dict())

    out = {}
    for name, fam, sp in specs:
        if fam == "gru":
            res = _run_gru(sp, stages, probe_envs, splits, sd_gru, seed, pos_weight)
        elif fam == "v1":
            res = _run_snn_v1(sp, stages, probe_envs, splits, sd_v1, seed, pos_weight)
        else:
            if sp.get("kwta", 0.0) > 0:
                sd = sd_v2_k4
            elif sp.get("encoding") == "delta_rate":
                sd = sd_v2_dr
            elif sp.get("T", 4) == 8:
                sd = sd_v2_d8
            else:
                sd = sd_v2_d4
            res = _run_snn_v2(sp, stages, probe_envs, splits, sd, seed, pos_weight)
        out[name] = res
    return seed, out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes_v2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--init-epochs", type=int, default=14)
    parser.add_argument("--pos-weight", type=float, default=1.5)
    parser.add_argument("--out-prefix", default="level1_v2")
    args = parser.parse_args()

    torch.set_num_threads(1)
    ep_dir = pathlib.Path(args.ep_dir)
    if not (ep_dir / "env_A.npz").exists():
        print(f"ERROR: {ep_dir}/env_A.npz not found!", file=sys.stderr)
        return 1
    splits = load_env_splits(ep_dir, ["A", "B", "C", "U"])
    x_dim = splits["A"]["x_train"].shape[1]
    y_dim = splits["A"]["y_train"].shape[1]

    curricula = {
        "ABCA": (["A", "B", "C", "A"], ["A", "B", "C"]),
        "CBAC": (["C", "B", "A", "C"], ["C", "B", "A"]),
        "ABCBCA": (["A", "B", "C", "B", "C", "A"], ["A", "B", "C"]),
    }

    specs = [
        # Traditional GRU baselines + generous memory scaling
        ("GRU_frozen",         "gru", dict(mode="frozen", replay_bytes=0)),
        ("GRU_no_replay",      "gru", dict(mode="online_ft", replay_bytes=0)),
        ("GRU_rep_256k",       "gru", dict(mode="online_replay", replay_bytes=261_740)),
        ("GRU_rep_1M",         "gru", dict(mode="online_replay", replay_bytes=1_048_576)),
        ("GRU_rep_4M",         "gru", dict(mode="online_replay", replay_bytes=4_194_304)),
        ("GRU_gated_256k",     "gru", dict(mode="online_replay_gated", replay_bytes=261_740)),
        # STILL v1 baselines (before upgrade)
        ("SNNv1_no_replay",    "v1",  dict(mode="local_no_replay", replay_bytes=0)),
        ("SNNv1_rep_256k",     "v1",  dict(mode="local_replay", replay_bytes=169_280)),
        ("SNNv1_gate_256k",    "v1",  dict(mode="still_full", replay_bytes=169_280)),
        # STILL v2 literature-backed ablation ladder + generous memory scaling
        ("SNNv2_frozen",       "v2",  dict(mode="frozen", replay_bytes=0, T=4, encoding="direct")),
        ("SNNv2_no_replay",    "v2",  dict(mode="still_v2_full", replay_bytes=0, T=4, encoding="direct", plastic_fc1=True, meta=True, agmp=True)),
        ("SNNv2_base_256k",    "v2",  dict(mode="local_replay", replay_bytes=250_000, T=4, encoding="direct", plastic_fc1=False)),
        ("SNNv2_fc1_256k",     "v2",  dict(mode="local_replay", replay_bytes=250_000, T=4, encoding="direct", plastic_fc1=True)),
        ("SNNv2_erbp_256k",    "v2",  dict(mode="local_replay", replay_bytes=250_000, T=4, encoding="direct", plastic_fc1=True, fb="erbp")),
        ("SNNv2_kwta_256k",    "v2",  dict(mode="local_replay", replay_bytes=250_000, T=4, encoding="direct", plastic_fc1=True, kwta=0.35)),
        ("SNNv2_full_256k",    "v2",  dict(mode="still_v2_full", replay_bytes=250_000, T=4, encoding="direct", plastic_fc1=True, meta=True, agmp=True)),
        ("SNNv2_full_1M",      "v2",  dict(mode="still_v2_full", replay_bytes=1_048_576, T=4, encoding="direct", plastic_fc1=True, meta=True, agmp=True)),
        ("SNNv2_full_4M",      "v2",  dict(mode="still_v2_full", replay_bytes=4_194_304, T=4, encoding="direct", plastic_fc1=True, meta=True, agmp=True)),
        # Direct vs delta_rate & T=4 vs T=8 controlled ablations
        ("SNNv2_delta_256k",   "v2",  dict(mode="still_v2_full", replay_bytes=250_000, T=4, encoding="delta_rate", plastic_fc1=True, meta=True, agmp=True)),
        ("SNNv2_T8_256k",      "v2",  dict(mode="still_v2_full", replay_bytes=250_000, T=8, encoding="direct", plastic_fc1=True, meta=True, agmp=True)),
    ]

    summary: dict = {
        "ep_dir": str(ep_dir),
        "seeds": args.seeds,
        "pos_weight": args.pos_weight,
        "curricula": {},
        "wilcoxon": {},
        "system_track": "not reported (software-only, no physical neuromorphic hardware measured)",
    }

    t_all = time.monotonic()
    for cname, (stages, probe_envs) in curricula.items():
        first_env = stages[0]
        raw_runs: dict[str, list[dict]] = {name: [] for name, _, _ in specs}
        print(f"\n================ {cname} ({'->'.join(stages)}, {len(args.seeds)} seeds, {args.workers} workers) ================", flush=True)
        jobs = [(cname, stages, probe_envs, splits, specs, seed, args.init_epochs, args.pos_weight) for seed in args.seeds]
        by_seed: dict[int, dict] = {}
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
            futs = {ex.submit(_run_one_seed, j): j[5] for j in jobs}
            done_n = 0
            for fut in as_completed(futs):
                sd_id, out_map = fut.result()
                by_seed[sd_id] = out_map
                done_n += 1
                if done_n in (1, len(jobs) // 2, len(jobs)) or done_n % 5 == 0:
                    print(f"  [{cname} {done_n}/{len(jobs)} seeds done | seed {sd_id:2d} | elapsed {time.monotonic() - t_all:.1f}s]", flush=True)
        # Preserve deterministic seed order for paired Wilcoxon tests!
        for seed in args.seeds:
            for name, _, _ in specs:
                raw_runs[name].append(by_seed[seed][name])

        print(f"\n{'Model':20s} {'Bytes':>9s} {'AUROC-AA':>13s} {'Brier-AA':>9s} {'ECE-AA':>7s} {'BWT(Br)':>8s} {'U-AUROC':>8s} {'SpkSp':>6s} {'p50(ms)':>8s}")
        models_out = {}
        for name, _, _ in specs:
            rs = raw_runs[name]
            agg = {
                "family": rs[0]["family"],
                "params": rs[0]["params"],
                "total_bytes": rs[0]["total_bytes"],
                "auroc_aa_mean": float(np.mean([r["auroc_aa"] for r in rs])),
                "auroc_aa_std": float(np.std([r["auroc_aa"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0,
                "auprc_aa_mean": float(np.mean([r["auprc_aa"] for r in rs])),
                "brier_aa_mean": float(np.mean([r["brier_aa"] for r in rs])),
                "ece_aa_mean": float(np.mean([r["ece_aa"] for r in rs])),
                "brier_bwt_mean": float(np.mean([r["brier_bwt"] for r in rs])),
                "ret_brier_mean": float(np.mean([r["ret_brier"] for r in rs])),
                "unseen_u_auroc_mean": float(np.mean([r["unseen_u_auroc"] for r in rs])),
                "sparsity_mean": float(np.mean([r["sparsity"] for r in rs])),
                "spike_layer_sparsity_mean": float(np.mean([r["spike_layer_sparsity"] for r in rs])),
                "lat_p50_ms": float(np.mean([r["lat_p50_ms"] for r in rs])),
                "lat_p99_ms": float(np.mean([r["lat_p99_ms"] for r in rs])),
                "macs": rs[0]["macs"],
                "sops": float(np.mean([r["sops"] for r in rs])),
            }
            models_out[name] = agg
            print(
                f"{name:20s} {agg['total_bytes']:9d} "
                f"{agg['auroc_aa_mean']:6.3f}±{agg['auroc_aa_std']:5.3f} "
                f"{agg['brier_aa_mean']:9.4f} {agg['ece_aa_mean']:7.4f} "
                f"{agg['brier_bwt_mean']:+8.4f} {agg['unseen_u_auroc_mean']:8.3f} "
                f"{agg['spike_layer_sparsity_mean']:6.3f} {agg['lat_p50_ms']:8.2f}"
            )
        summary["curricula"][cname] = {"stages": stages, "probe_envs": probe_envs, "models": models_out}

        # Paired Wilcoxon tests (n=15) on key head-to-head research questions
        pairs = [
            ("SNNv2_full_256k", "GRU_rep_256k"),
            ("SNNv2_full_256k", "SNNv1_rep_256k"),
            ("SNNv2_full_1M", "GRU_rep_1M"),
            ("SNNv2_full_4M", "GRU_rep_4M"),
            ("SNNv2_no_replay", "GRU_no_replay"),
            ("SNNv2_no_replay", "SNNv1_no_replay"),
            ("SNNv2_fc1_256k", "SNNv2_base_256k"),
            ("SNNv2_erbp_256k", "SNNv2_fc1_256k"),
            ("SNNv2_full_256k", "SNNv2_delta_256k"),
            ("SNNv2_full_256k", "SNNv2_T8_256k"),
        ]
        wt = {}
        print(f"\n--- Wilcoxon ({cname}, n={len(args.seeds)}) ---")
        for a, b in pairs:
            wa = _safe_wilcoxon([r["auroc_aa"] for r in raw_runs[a]], [r["auroc_aa"] for r in raw_runs[b]])
            wb = _safe_wilcoxon([r["brier_aa"] for r in raw_runs[a]], [r["brier_aa"] for r in raw_runs[b]])
            wt[f"{a}_vs_{b}_auroc"] = wa
            wt[f"{a}_vs_{b}_brier"] = wb
            print(f"  {a:18s} vs {b:16s} | dAUROC={wa['diff']:+.4f} (p={wa['p']:.4g}) | dBrier={wb['diff']:+.4f} (p={wb['p']:.4g})")
        summary["wilcoxon"][cname] = wt

    # Modeled 45 nm energy (Algorithm Track — transparent, NOT measured!)
    gru_m = summary["curricula"]["ABCA"]["models"]["GRU_rep_256k"]
    v1_m = summary["curricula"]["ABCA"]["models"]["SNNv1_rep_256k"]
    v2_m = summary["curricula"]["ABCA"]["models"]["SNNv2_full_256k"]
    e_gru_i8 = model_layer_energy("GRU INT8 (1MB SRAM)", int(gru_m["macs"]), 1, int(gru_m["macs"]), HOROWITZ_45NM_PJ["int8_mac"], int(gru_m["macs"]) // 8, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, 0.03223)
    e_gru_fp = model_layer_energy("GRU FP32 (1MB SRAM)", int(gru_m["macs"]), 1, int(gru_m["macs"]), HOROWITZ_45NM_PJ["fp32_mac"], int(gru_m["macs"]) // 2, HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, 0.03223)
    e_v1_pk = model_layer_energy("SNN v1 T=8 packed", int(v1_m["sops"]), 1, int(v1_m["sops"]), HOROWITZ_45NM_PJ["int32_add"], max(1, int(v1_m["sops"]) // 8), HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, 0.03363)
    e_v2_pk = model_layer_energy("SNN v2 T=4 direct packed", int(v2_m["sops"]), 1, int(v2_m["sops"]), HOROWITZ_45NM_PJ["int32_add"], max(1, int(v2_m["sops"]) // 8), HOROWITZ_45NM_PJ["sram_1mb_64b"], 1.0, 0.03394)
    summary["energy_modeled_45nm_uj"] = {
        "GRU_INT8_dyn": e_gru_i8.dynamic_total_uj,
        "GRU_FP32_dyn": e_gru_fp.dynamic_total_uj,
        "SNN_v1_T8_packed_dyn": e_v1_pk.dynamic_total_uj,
        "SNN_v2_T4_direct_packed_dyn": e_v2_pk.dynamic_total_uj,
        "SRAM_leak_1ms_32kB": e_gru_i8.leakage_uj,
        "note": "Algorithm Track modeled Horowitz ISSCC 2014 45 nm ratios ONLY; excludes membrane leak updates, router & trace R/W.",
    }
    print("\n=== Modeled 45 nm Dynamic Energy (Algorithm Track, NOT measured) ===")
    for k, v in summary["energy_modeled_45nm_uj"].items():
        print(f"  {k}: {v}")

    out_json = REPO_ROOT / "results" / f"{args.out_prefix}_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json} in {time.monotonic() - t_all:.1f}s")

    # Plot 1: Memory Pareto Curves (AUROC-AA & Brier-AA vs Total Bytes) across ABCA, CBAC, ABCBCA
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    fig.suptitle(f"STILL v2 vs STILL v1 vs GRU — Performance vs Total Memory Pareto (n={len(args.seeds)} seeds)", fontsize=12.5, fontweight="bold")
    series = [
        ("GRU", ["GRU_no_replay", "GRU_rep_256k", "GRU_rep_1M", "GRU_rep_4M"], "#2563eb", "o-"),
        ("STILL v1", ["SNNv1_no_replay", "SNNv1_rep_256k"], "#94a3b8", "s--"),
        ("STILL v2 (OTTT+PLIF+TACOS+AGMP)", ["SNNv2_no_replay", "SNNv2_full_256k", "SNNv2_full_1M", "SNNv2_full_4M"], "#dc2626", "D-"),
    ]
    for ci, cname in enumerate(["ABCA", "CBAC", "ABCBCA"]):
        md = summary["curricula"][cname]["models"]
        for lbl, names, col, sty in series:
            xs = [md[nm]["total_bytes"] / 1024.0 for nm in names]
            au = [md[nm]["auroc_aa_mean"] for nm in names]
            br = [md[nm]["brier_aa_mean"] for nm in names]
            axes[0, ci].plot(xs, au, sty, color=col, linewidth=2.0, markersize=6.5, label=lbl)
            axes[1, ci].plot(xs, br, sty, color=col, linewidth=2.0, markersize=6.5, label=lbl)
        axes[0, ci].set_title(f"{cname} — AUROC-AA (↑ better)")
        axes[1, ci].set_title(f"{cname} — Brier-AA (↓ better)")
        for r in (0, 1):
            axes[r, ci].set_xscale("symlog", linthresh=128)
            axes[r, ci].set_xlabel("Total Memory (KiB, exact tracked bytes)")
            axes[r, ci].grid(True, alpha=0.3)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=3, fontsize=9.5, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    p_par = REPO_ROOT / "results" / f"{args.out_prefix}_pareto.png"
    fig.savefig(p_par, dpi=140)
    print(f"Saved {p_par}")

    # Plot 2: Ablation bar chart (v1 -> v2 -> GRU at 256 KiB replay)
    ab_names = ["GRU_rep_256k", "SNNv1_rep_256k", "SNNv2_base_256k", "SNNv2_fc1_256k", "SNNv2_erbp_256k", "SNNv2_kwta_256k", "SNNv2_full_256k", "SNNv2_delta_256k", "SNNv2_T8_256k"]
    ab_cols = ["#2563eb", "#64748b", "#fca5a5", "#f87171", "#fb923c", "#a855f7", "#dc2626", "#14b8a6", "#991b1b"]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle(f"STILL v2 Component Ablation vs GRU & STILL v1 (n={len(args.seeds)} seeds, AUROC-AA ↑)", fontsize=12, fontweight="bold")
    x = np.arange(len(ab_names))
    for ci, cname in enumerate(["ABCA", "CBAC", "ABCBCA"]):
        md = summary["curricula"][cname]["models"]
        vals = [md[nm]["auroc_aa_mean"] for nm in ab_names]
        errs = [md[nm]["auroc_aa_std"] for nm in ab_names]
        axes[ci].bar(x, vals, yerr=errs, capsize=2.5, color=ab_cols)
        axes[ci].set_title(cname)
        axes[ci].set_xticks(x)
        axes[ci].set_xticklabels([n.replace("_256k", "") for n in ab_names], rotation=35, ha="right", fontsize=8)
        axes[ci].set_ylim(0.55, 0.95)
        axes[ci].grid(True, axis="y", alpha=0.3)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p_ab = REPO_ROOT / "results" / f"{args.out_prefix}_ablation.png"
    fig.savefig(p_ab, dpi=140)
    print(f"Saved {p_ab}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
