#!/usr/bin/env python3
"""Tier-1 Publication-Grade Benchmark Suite (STILL v2 vs GRU/DER++/A-GEM/MLP/TCN/Joint).

Delivers:
  1. Strong task-free continual-learning baselines: DER++, A-GEM, MLP (33,632 exact parity),
     TCN (causal 1D-Conv), SNNv2_DERpp (zero-backprop distillation), and Joint upper bounds.
  2. NeuroBench-compliant Static + Workload table (Nature Comm. Feb 2025; System Track: not reported).
  3. rliable-style robust statistics: IQM, stratified bootstrap 95% CIs (10k resamples),
     Holm-Bonferroni corrected paired Wilcoxon tests, and performance profiles.
  4. Calibration reliability diagrams (confidence vs empirical collision rate + ECE).
  5. Measured software runtime profile (RSS MiB, throughput Hz, p50/p95/p99 ms, 1 thread).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
import os
import pathlib
import resource
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon
import torch
import torch.nn as nn

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor
from still_ml.ann.baselines import (
    ByteTrackedLogitReplayBuffer,
    MLPRiskPredictor,
    OnlineANNCLAgent,
    TCNRiskPredictor,
    evaluate_stream_ann,
)
from still_ml.common import compute_prediction_metrics, expected_calibration_error
from still_ml.common.stats_rliable import (
    holm_bonferroni,
    interquartile_mean,
    performance_profile,
    stratified_bootstrap_ci,
)
from still_ml.runners.run_level1_ann import load_env_splits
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
            if is_tcn:
                logits, _ = model(bx.unsqueeze(1).expand(-1, model.window, -1), None)
            else:
                logits, _ = model(bx, None)
            loss = crit(logits, by)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def _train_joint_snn_v2(model: STILLv2SpikingPredictor, x: np.ndarray, y: np.ndarray, epochs: int, pw: float, seed: int) -> None:
    train_offline_init_snn_v2(model, x, y, epochs=epochs, lr=2e-3, batch_size=32, pos_weight=pw, device="cpu", seed=seed, use_tmc=True)


def _snn_v2_derpp_adapt(agent: STILLv2OnlineAgent, zbuf: ByteTrackedLogitReplayBuffer, xp_np: np.ndarray, yp_np: np.ndarray, alpha: float = 0.4, beta: float = 0.6) -> None:
    """Zero-backprop DER++ adaptation for STILL v2 using saved logits."""
    agent._step += 1
    agent.model.eval()
    xp = torch.as_tensor(xp_np, dtype=torch.float32).view(1, -1)
    yp = torch.as_tensor(yp_np, dtype=torch.float32).view(1, -1)
    with torch.no_grad():
        z_pre = agent.model(xp, state=None)
        probs = torch.sigmoid(z_pre)
        pre_loss = float(torch.mean(-(agent.pos_weight * yp * torch.log(probs.clamp_min(1e-6)) + (1.0 - yp) * torch.log((1.0 - probs).clamp_min(1e-6)))).item())
        gain = 1.0
        if agent.gate is not None:
            gain, z = agent.gate.update(pre_loss)
            agent.last_gain = gain; agent.last_z = z
        agent._ottt_local_update(xp, yp, gain=gain, update_traces=True)
        if len(zbuf) >= 4:
            k = min(agent.replay_batch_size, len(zbuf))
            bx1, by1, bz1 = zbuf.sample(k)
            bxt = torch.as_tensor(bx1, dtype=torch.float32)
            bzt = torch.as_tensor(bz1, dtype=torch.float32)
            byt = torch.as_tensor(by1, dtype=torch.float32)
            # Soft target = blended saved probability (distillation) + ground-truth label (zero autograd!)
            soft_y = alpha * torch.sigmoid(bzt) + beta * byt
            agent._ottt_local_update(bxt, soft_y, gain=0.5 * (gain + 0.6), update_traces=False)
        zbuf.add(xp_np, yp_np, z_pre.squeeze(0).cpu().numpy(), step=agent._step)


def _eval_pack(yt_list: list[np.ndarray], yp_list: list[np.ndarray], yt_u: np.ndarray, yp_u: np.ndarray, total_bytes: int, params: int, macs: float, sops: float, n_ops: float, spk_sp: float, conn_sp: float = 0.0, exec_steps: int = 1):
    yt = np.concatenate([y.reshape(-1) for y in yt_list])
    yp = np.concatenate([p.reshape(-1) for p in yp_list])
    pm = compute_prediction_metrics(yt, yp)
    ece = float(expected_calibration_error(yt, yp))
    pu = compute_prediction_metrics(yt_u.reshape(-1), yp_u.reshape(-1))
    return {
        "params": int(params),
        "total_bytes": int(total_bytes),
        "auroc": float(pm["auroc"]),
        "auprc": float(pm["auprc"]),
        "brier": float(pm["brier"]),
        "ece": ece,
        "u_auroc": float(pu["auroc"]),
        "macs": float(macs),
        "sops": float(sops),
        "neuron_ops": float(n_ops),
        "spike_layer_sparsity": float(spk_sp),
        "connection_sparsity": float(conn_sp),
        "exec_steps": int(exec_steps),
    }


def _reliability_bins(yt: np.ndarray, yp: np.ndarray, n_bins: int = 10) -> dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, cnts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (yp >= lo) & (yp < hi if i < n_bins - 1 else yp <= hi)
        if np.any(m):
            confs.append(float(yp[m].mean()))
            accs.append(float(yt[m].mean()))
            cnts.append(int(m.sum()))
    return {"conf": confs, "acc": accs, "count": cnts}


def _run_seed_job(args_tuple):
    cname, stages, probe_envs, splits, seed, init_ep, pw, keep_preds = args_tuple
    torch.set_num_threads(1)
    f_env = stages[0]
    x_dim = splits[f_env]["x_train"].shape[1]
    y_dim = splits[f_env]["y_train"].shape[1]

    # Joint interleaved offline upper bounds (same seed, all A/B/C train splits combined!)
    x_all = np.concatenate([splits[e]["x_train"] for e in ("A", "B", "C")], axis=0)
    y_all = np.concatenate([splits[e]["y_train"] for e in ("A", "B", "C")], axis=0)

    m_gru0 = GRURiskPredictor(x_dim, 64, 64, y_dim)
    _train_ann(m_gru0, splits[f_env]["x_train"], splits[f_env]["y_train"], init_ep, 2e-3, 32, pw, seed)
    sd_gru = copy.deepcopy(m_gru0.state_dict())

    m_mlp0 = MLPRiskPredictor(x_dim, 160, 108, y_dim)
    _train_ann(m_mlp0, splits[f_env]["x_train"], splits[f_env]["y_train"], init_ep, 2e-3, 32, pw, seed)
    sd_mlp = copy.deepcopy(m_mlp0.state_dict())

    m_tcn0 = TCNRiskPredictor(x_dim, 64, 3, 5, y_dim)
    _train_ann(m_tcn0, splits[f_env]["x_train"], splits[f_env]["y_train"], init_ep, 2e-3, 32, pw, seed)
    sd_tcn = copy.deepcopy(m_tcn0.state_dict())

    m_v10 = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
    train_offline_init_snn(m_v10, splits[f_env]["x_train"], splits[f_env]["y_train"], init_ep, 2e-3, 32, pw, "cpu", seed)
    sd_v1 = copy.deepcopy(m_v10.state_dict())

    m_v20 = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct")
    train_offline_init_snn_v2(m_v20, splits[f_env]["x_train"], splits[f_env]["y_train"], init_ep, 2e-3, 32, pw, "cpu", seed, use_tmc=True)
    sd_v2 = copy.deepcopy(m_v20.state_dict())

    out: dict[str, dict] = {}
    preds_keep: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _eval_ann_model(name, model, total_bytes, exec_steps=1):
        yts, yps = [], []
        for pe in probe_envs:
            yt, yp = evaluate_stream_ann(model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
            yts.append(yt); yps.append(yp)
        yt_u, yp_u = evaluate_stream_ann(model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"])
        nops = float(model.neuron_ops_per_step()) if hasattr(model, "neuron_ops_per_step") else float(4 * model.hidden_dim)
        out[name] = _eval_pack(yts, yps, yt_u, yp_u, total_bytes, model.count_params(), model.estimate_macs_per_step(), 0.0, nops, 0.0, 0.0, exec_steps)
        if keep_preds and name in ("GRU_rep_256k", "GRU_DERpp_256k", "MLP_rep_256k", "TCN_rep_256k"):
            preds_keep[name] = (np.concatenate([y.reshape(-1) for y in yts]), np.concatenate([p.reshape(-1) for p in yps]))

    def _run_ann_cl(name, model_cls, model_args, sd, mode, rep_b):
        torch.manual_seed(seed); np.random.seed(seed)
        m = model_cls(*model_args); m.load_state_dict(copy.deepcopy(sd))
        ag = OnlineANNCLAgent(m, mode=mode, lr=1.5e-3, replay_max_bytes=rep_b, pos_weight=pw, seed=seed)
        for st in stages:
            xs, ys = splits[st]["x_train"], splits[st]["y_train"]
            for i in range(len(xs)):
                ag.adapt_step(xs[i], ys[i])
        _eval_ann_model(name, ag.model, ag.total_memory_bytes()["total_bytes"])

    # Joint upper bounds (only need once, identical across curricula!)
    mj_g = GRURiskPredictor(x_dim, 64, 64, y_dim)
    _train_ann(mj_g, x_all, y_all, init_ep, 2e-3, 32, pw, seed)
    _eval_ann_model("GRU_Joint", mj_g, mj_g.param_bytes() + mj_g.state_bytes(1))

    mj_s = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct")
    _train_joint_snn_v2(mj_s, x_all, y_all, init_ep, pw, seed)
    yts, yps, sps, leaks, spk_s = [], [], [], [], []
    for pe in probe_envs:
        yt, yp, ops = evaluate_stream_snn_v2(mj_s, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
        yts.append(yt); yps.append(yp); sps.append(ops["active_sops"]); leaks.append(ops["membrane_leak_ops"]); spk_s.append(ops["spike_layer_sparsity"])
    yt_u, yp_u, _ = evaluate_stream_snn_v2(mj_s, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"])
    out["SNNv2_Joint"] = _eval_pack(yts, yps, yt_u, yp_u, mj_s.param_bytes() + mj_s.state_bytes(1), mj_s.count_params(), 0.0, float(np.mean(sps)), float(np.mean(leaks)), float(np.mean(spk_s)), 0.0, 4)

    # Strong ANN continual-learning & non-RNN baselines
    _run_ann_cl("GRU_rep_256k",   GRURiskPredictor, (x_dim, 64, 64, y_dim), sd_gru, "online_replay", 261_740)
    _run_ann_cl("GRU_DERpp_256k", GRURiskPredictor, (x_dim, 64, 64, y_dim), sd_gru, "derpp", 261_740)
    _run_ann_cl("GRU_DERpp_1M",   GRURiskPredictor, (x_dim, 64, 64, y_dim), sd_gru, "derpp", 1_048_576)
    _run_ann_cl("GRU_AGEM_256k",  GRURiskPredictor, (x_dim, 64, 64, y_dim), sd_gru, "agem", 261_740)
    _run_ann_cl("MLP_rep_256k",   MLPRiskPredictor, (x_dim, 160, 108, y_dim), sd_mlp, "online_replay", 256_368)
    _run_ann_cl("MLP_DERpp_256k", MLPRiskPredictor, (x_dim, 160, 108, y_dim), sd_mlp, "derpp", 256_368)
    _run_ann_cl("TCN_rep_256k",   TCNRiskPredictor, (x_dim, 64, 3, 5, y_dim), sd_tcn, "online_replay", 271_988)

    # STILL v1 baseline
    torch.manual_seed(seed); np.random.seed(seed)
    mv1 = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
    mv1.load_state_dict(copy.deepcopy(sd_v1))
    av1 = STILLOnlineAgent(mv1, mode="local_replay", lr_local=4e-3, replay_max_bytes=169_280, pos_weight=pw, use_homeostasis=False, seed=seed)
    for st in stages:
        xs, ys = splits[st]["x_train"], splits[st]["y_train"]
        for i in range(len(xs)):
            av1.adapt_step(xs[i], ys[i])
    yts, yps, sps, leaks, spk_s = [], [], [], [], []
    for pe in probe_envs:
        yt, yp, ops = evaluate_stream_snn(av1.model, splits[pe]["x_eval"], splits[pe]["y_eval"])
        yts.append(yt); yps.append(yp); sps.append(ops["active_sops"]); leaks.append(ops["membrane_leak_ops"]); spk_s.append(ops["activation_sparsity"])
    yt_u, yp_u, _ = evaluate_stream_snn(av1.model, splits["U"]["x_eval"], splits["U"]["y_eval"])
    out["SNNv1_rep_256k"] = _eval_pack(yts, yps, yt_u, yp_u, av1.total_memory_bytes()["total_bytes"], mv1.count_params(), 0.0, float(np.mean(sps)), float(np.mean(leaks)), float(np.mean(spk_s)), 0.0, 8)
    if keep_preds:
        preds_keep["SNNv1_rep_256k"] = (np.concatenate([y.reshape(-1) for y in yts]), np.concatenate([p.reshape(-1) for p in yps]))

    # STILL v2 variants (ER, Full, Full+DER++, Full 1M)
    for name, amode, rep_b, use_derpp, use_meta, use_agmp in [
        ("SNNv2_fc1_256k",   "local_replay",  250_000,   False, False, False),
        ("SNNv2_full_256k",  "still_v2_full", 250_000,   False, True,  True),
        ("SNNv2_DERpp_256k", "still_v2_full", 0,         True,  True,  True),
        ("SNNv2_full_1M",    "still_v2_full", 1_048_576, False, True,  True),
    ]:
        torch.manual_seed(seed); np.random.seed(seed)
        mv2 = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct")
        mv2.load_state_dict(copy.deepcopy(sd_v2))
        av2 = STILLv2OnlineAgent(
            mv2, mode=amode, lr_local=3e-3, replay_max_bytes=rep_b, pos_weight=pw,
            plastic_fc1=True, use_metaplasticity=use_meta, use_astrocyte_gate=use_agmp,
            use_local_rms=True, g_min=0.35, seed=seed,
        )
        zbuf = ByteTrackedLogitReplayBuffer(250_000, x_dim, y_dim, seed=seed) if use_derpp else None
        for st in stages:
            xs, ys = splits[st]["x_train"], splits[st]["y_train"]
            for i in range(len(xs)):
                if zbuf is not None:
                    _snn_v2_derpp_adapt(av2, zbuf, xs[i], ys[i])
                else:
                    av2.adapt_step(xs[i], ys[i])
        yts, yps, sps, leaks, spk_s = [], [], [], [], []
        for pe in probe_envs:
            yt, yp, ops = evaluate_stream_snn_v2(av2.model, splits[pe]["x_eval"], splits[pe]["y_eval"], splits[pe]["ep_eval"])
            yts.append(yt); yps.append(yp); sps.append(ops["active_sops"]); leaks.append(ops["membrane_leak_ops"]); spk_s.append(ops["spike_layer_sparsity"])
        yt_u, yp_u, _ = evaluate_stream_snn_v2(av2.model, splits["U"]["x_eval"], splits["U"]["y_eval"], splits["U"]["ep_eval"])
        tb = av2.total_memory_bytes()["total_bytes"] + (zbuf.allocated_bytes if zbuf is not None else 0)
        out[name] = _eval_pack(yts, yps, yt_u, yp_u, tb, mv2.count_params(), 0.0, float(np.mean(sps)), float(np.mean(leaks)), float(np.mean(spk_s)), 0.0, 4)
        if keep_preds and name in ("SNNv2_full_256k", "SNNv2_DERpp_256k"):
            preds_keep[name] = (np.concatenate([y.reshape(-1) for y in yts]), np.concatenate([p.reshape(-1) for p in yps]))

    return seed, out, preds_keep


def _profile_runtime() -> dict:
    """Measured single-thread CPU latency, throughput (Hz), and process RSS (clearly software-only)."""
    torch.set_num_threads(1)
    x = np.random.default_rng(0).normal(0, 0.5, size=(76,)).astype(np.float32)
    configs = [
        ("GRU (64h)", lambda: GRURiskPredictor(76, 64, 64, 36), lambda m: m(torch.from_numpy(x).view(1, -1), None)),
        ("MLP (160/108)", lambda: MLPRiskPredictor(76, 160, 108, 36), lambda m: m(torch.from_numpy(x).view(1, -1), None)),
        ("TCN (k=3, w=5)", lambda: TCNRiskPredictor(76, 64, 3, 5, 36), lambda m: m(torch.from_numpy(x).view(1, -1), None)),
        ("STILL v1 (T=8)", lambda: STILLSpikingPredictor(76, 160, 108, 36, timesteps=8), lambda m: m(torch.from_numpy(x).view(1, -1))),
        ("STILL v2 (T=4)", lambda: STILLv2SpikingPredictor(76, 160, 108, 36, timesteps=4), lambda m: m(torch.from_numpy(x).view(1, -1))),
    ]
    prof = {"peak_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0), "models": {}}
    for lbl, mk, fn in configs:
        m = mk().eval()
        with torch.no_grad():
            for _ in range(50):
                fn(m)
            ts = []
            for _ in range(600):
                t0 = time.perf_counter()
                fn(m)
                ts.append((time.perf_counter() - t0) * 1000.0)
        p50, p95, p99 = np.percentile(ts, [50, 95, 99])
        prof["models"][lbl] = {
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "throughput_hz": float(1000.0 / max(np.mean(ts), 1e-6)),
            "params": int(sum(p.numel() for p in m.parameters())),
        }
    return prof


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes_v2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(15)))
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--init-epochs", type=int, default=14)
    parser.add_argument("--pos-weight", type=float, default=1.5)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "tier1_bench_summary_n15.json"))
    args = parser.parse_args()

    splits = load_env_splits(pathlib.Path(args.ep_dir), ["A", "B", "C", "U"])
    curricula = {
        "ABCA": (["A", "B", "C", "A"], ["A", "B", "C"]),
        "CBAC": (["C", "B", "A", "C"], ["C", "B", "A"]),
        "ABCBCA": (["A", "B", "C", "B", "C", "A"], ["A", "B", "C"]),
    }
    model_order = [
        "GRU_Joint", "SNNv2_Joint",
        "GRU_rep_256k", "GRU_DERpp_256k", "GRU_DERpp_1M", "GRU_AGEM_256k",
        "MLP_rep_256k", "MLP_DERpp_256k", "TCN_rep_256k",
        "SNNv1_rep_256k", "SNNv2_fc1_256k", "SNNv2_full_256k", "SNNv2_DERpp_256k", "SNNv2_full_1M",
    ]

    summary: dict = {
        "seeds": args.seeds,
        "system_track": "not reported (software-only, no physical neuromorphic hardware measured)",
        "statistical_unit": f"n={len(args.seeds)} independent seeds (curricula clustered per seed before paired Wilcoxon)",
        "curricula": {},
        "rliable": {},
        "wilcoxon_raw_n15": {},
        "wilcoxon_holm_n15": {},
        "wilcoxon_ci95_n15": {},
        "neurobench": {},
        "reliability": {},
    }
    cache_dir = REPO_ROOT / "results" / "_tier1_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_auroc_strata: dict[str, dict[str, list[float]]] = {m: {} for m in model_order}
    all_brier_strata: dict[str, dict[str, list[float]]] = {m: {} for m in model_order}
    t0 = time.monotonic()

    for cname, (stages, probe_envs) in curricula.items():
        print(f"\n================ TIER-1 {cname} ({len(args.seeds)} seeds, {args.workers} workers) ================", flush=True)
        jobs = [(cname, stages, probe_envs, splits, sd, args.init_epochs, args.pos_weight, (cname == "ABCA" and sd == args.seeds[0])) for sd in args.seeds]
        by_seed = {}
        pending = []
        for j in jobs:
            cfp = cache_dir / f"{cname}_s{j[4]}.json"
            if cfp.exists() and not j[7]:
                by_seed[j[4]] = json.loads(cfp.read_text())
            else:
                pending.append(j)
        if by_seed:
            print(f"  [loaded {len(by_seed)} cached seeds for {cname}]", flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=min(args.workers, len(pending))) as ex:
                futs = {ex.submit(_run_seed_job, j): j[4] for j in pending}
                done = len(by_seed)
                for fut in as_completed(futs):
                    sd_id, res_map, pk = fut.result()
                    by_seed[sd_id] = res_map
                    (cache_dir / f"{cname}_s{sd_id}.json").write_text(json.dumps(res_map))
                    if pk:
                        for mn, (yt, yp) in pk.items():
                            summary["reliability"][mn] = _reliability_bins(yt, yp, n_bins=10)
                            summary["reliability"][mn]["ece"] = float(expected_calibration_error(yt, yp))
                    done += 1
                    if done in (1, len(jobs) // 2, len(jobs)) or done % 5 == 0:
                        print(f"  [{cname} {done}/{len(jobs)} | elapsed {time.monotonic() - t0:.1f}s]", flush=True)

        summary["curricula"][cname] = {}
        print(f"\n{'Model':18s} {'Params':>7s} {'Bytes':>9s} {'AUROC':>12s} {'AUPRC':>6s} {'Brier':>7s} {'ECE':>6s} {'U-AUR':>6s} {'SpkSp':>6s}")
        for m in model_order:
            rs = [by_seed[sd][m] for sd in args.seeds]
            au = [r["auroc"] for r in rs]
            br = [r["brier"] for r in rs]
            all_auroc_strata[m][cname] = au
            all_brier_strata[m][cname] = br
            agg = {
                "params": rs[0]["params"],
                "total_bytes": rs[0]["total_bytes"],
                "auroc_mean": float(np.mean(au)),
                "auroc_std": float(np.std(au, ddof=1)),
                "auprc_mean": float(np.mean([r["auprc"] for r in rs])),
                "brier_mean": float(np.mean(br)),
                "ece_mean": float(np.mean([r["ece"] for r in rs])),
                "u_auroc_mean": float(np.mean([r["u_auroc"] for r in rs])),
                "macs": rs[0]["macs"],
                "sops": float(np.mean([r["sops"] for r in rs])),
                "neuron_ops": float(np.mean([r["neuron_ops"] for r in rs])),
                "spike_layer_sparsity": float(np.mean([r["spike_layer_sparsity"] for r in rs])),
                "connection_sparsity": 0.0,
                "exec_steps": rs[0]["exec_steps"],
            }
            summary["curricula"][cname][m] = agg
            print(f"{m:18s} {agg['params']:7d} {agg['total_bytes']:9d} {agg['auroc_mean']:5.3f}±{agg['auroc_std']:5.3f} {agg['auprc_mean']:6.3f} {agg['brier_mean']:7.4f} {agg['ece_mean']:6.4f} {agg['u_auroc_mean']:6.3f} {agg['spike_layer_sparsity']:6.3f}")

    # rliable IQM + Stratified Bootstrap 95% CIs across ALL 3 curricula (45 runs/model!)
    print("\n=== rliable Aggregate Metrics Across All 3 Curricula (n=45 runs/model, 10k stratified bootstraps) ===")
    print(f"{'Model':18s} {'IQM AUROC [95% CI]':>24s} {'IQM Brier [95% CI]':>24s}")
    for m in model_order:
        ap, al, ah = stratified_bootstrap_ci(all_auroc_strata[m], interquartile_mean, n_boot=10_000, seed=42)
        bp, bl, bh = stratified_bootstrap_ci(all_brier_strata[m], interquartile_mean, n_boot=10_000, seed=42)
        summary["rliable"][m] = {
            "auroc_iqm": ap, "auroc_ci_lo": al, "auroc_ci_hi": ah,
            "brier_iqm": bp, "brier_ci_lo": bl, "brier_ci_hi": bh,
        }
        print(f"{m:18s} {ap:6.3f} [{al:5.3f}, {ah:5.3f}]   {bp:7.4f} [{bl:6.4f}, {bh:6.4f}]")

    # Exact seed-clustered paired Wilcoxon tests (n=15 independent seeds; curricula averaged per seed!)
    from scipy.stats import t as student_t
    cmp_pairs = [
        ("SNNv2_full_256k", "GRU_DERpp_256k"),
        ("SNNv2_full_256k", "GRU_AGEM_256k"),
        ("SNNv2_full_256k", "GRU_rep_256k"),
        ("SNNv2_full_256k", "MLP_DERpp_256k"),
        ("SNNv2_full_256k", "TCN_rep_256k"),
        ("SNNv2_DERpp_256k", "GRU_DERpp_256k"),
        ("SNNv2_full_1M", "GRU_DERpp_1M"),
        ("SNNv2_full_256k", "SNNv1_rep_256k"),
        ("SNNv2_fc1_256k", "SNNv2_DERpp_256k"),
    ]
    n_sd = len(args.seeds)
    tcrit = float(student_t.ppf(0.975, df=max(n_sd - 1, 1)))
    raw_p_au, raw_p_br = {}, {}
    diffs_au, diffs_br, ci95_au, ci95_br = {}, {}, {}, {}
    for a, b in cmp_pairs:
        va = np.mean([all_auroc_strata[a][c] for c in curricula], axis=0)
        vb = np.mean([all_auroc_strata[b][c] for c in curricula], axis=0)
        ba = np.mean([all_brier_strata[a][c] for c in curricula], axis=0)
        bb = np.mean([all_brier_strata[b][c] for c in curricula], axis=0)
        da, db = va - vb, ba - bb
        k = f"{a}_vs_{b}"
        diffs_au[k] = float(da.mean())
        diffs_br[k] = float(db.mean())
        se_a = float(da.std(ddof=1) / np.sqrt(n_sd)) if n_sd > 1 else 0.0
        se_b = float(db.std(ddof=1) / np.sqrt(n_sd)) if n_sd > 1 else 0.0
        ci95_au[k] = [float(da.mean() - tcrit * se_a), float(da.mean() + tcrit * se_a)]
        ci95_br[k] = [float(db.mean() - tcrit * se_b), float(db.mean() + tcrit * se_b)]
        raw_p_au[k] = float(wilcoxon(da, alternative="two-sided", method="exact").pvalue) if not np.allclose(da, 0) else 1.0
        raw_p_br[k] = float(wilcoxon(db, alternative="two-sided", method="exact").pvalue) if not np.allclose(db, 0) else 1.0
    holm_au = holm_bonferroni(raw_p_au)
    holm_br = holm_bonferroni(raw_p_br)
    summary["wilcoxon_raw_n15"] = {"auroc": raw_p_au, "brier": raw_p_br, "diff_auroc": diffs_au, "diff_brier": diffs_br}
    summary["wilcoxon_holm_n15"] = {"auroc": holm_au, "brier": holm_br}
    summary["wilcoxon_ci95_n15"] = {"auroc": ci95_au, "brier": ci95_br}

    print(f"\n=== Exact Seed-Clustered Paired Wilcoxon (n={n_sd} independent seeds) + Holm-Bonferroni ===")
    for k in raw_p_au:
        print(f"  {k:36s} | dAU={diffs_au[k]:+.4f} [{ci95_au[k][0]:+.4f},{ci95_au[k][1]:+.4f}] p_holm={holm_au[k]:.4g} | dBr={diffs_br[k]:+.4f} p_holm={holm_br[k]:.4g}")

    # NeuroBench static + workload snapshot (ABCA)
    for m in model_order:
        d = summary["curricula"]["ABCA"][m]
        summary["neurobench"][m] = {
            "track": "Algorithm Track (System Track: not reported)",
            "params": d["params"],
            "total_bytes": d["total_bytes"],
            "connection_sparsity": d["connection_sparsity"],
            "execution_rate_steps_per_sample": d["exec_steps"],
            "activation_sparsity_spike_layers": d["spike_layer_sparsity"],
            "macs_or_sops": d["macs"] if d["macs"] > 0 else d["sops"],
            "neuron_ops": d["neuron_ops"],
            "auroc": d["auroc_mean"],
            "brier": d["brier_mean"],
            "ece": d["ece_mean"],
        }

    # Measured software runtime profile (CPU, 1 thread)
    summary["runtime_profile"] = _profile_runtime()
    print("\n=== Measured Software Runtime Profile (CPU, 1 thread, NOT neuromorphic HW) ===")
    print(f"  Peak RSS: {summary['runtime_profile']['peak_rss_mib']:.1f} MiB")
    for k, v in summary["runtime_profile"]["models"].items():
        print(f"  {k:16s} | p50={v['p50_ms']:.3f}ms p95={v['p95_ms']:.3f}ms p99={v['p99_ms']:.3f}ms | {v['throughput_hz']:.0f} Hz")

    out_json = pathlib.Path(args.out)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_json} in {time.monotonic() - t0:.1f}s")

    # Plot 1: rliable IQM bars + Performance Profiles
    plot_models = [
        ("GRU_Joint", "#0f172a"), ("SNNv2_Joint", "#450a0a"),
        ("SNNv2_fc1_256k", "#dc2626"), ("SNNv2_full_256k", "#ef4444"),
        ("SNNv2_DERpp_256k", "#b91c1c"), ("SNNv2_full_1M", "#7f1d1d"),
        ("SNNv1_rep_256k", "#94a3b8"),
        ("GRU_rep_256k", "#2563eb"), ("GRU_DERpp_256k", "#3b82f6"),
        ("GRU_DERpp_1M", "#1d4ed8"), ("GRU_AGEM_256k", "#60a5fa"),
        ("MLP_DERpp_256k", "#16a34a"), ("TCN_rep_256k", "#d97706"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.suptitle("Tier-1 Robust Comparison: IQM + Stratified Bootstrap 95% CIs & Performance Profiles (n=45 runs/model)", fontsize=12, fontweight="bold")
    ys = np.arange(len(plot_models))
    iqms = [summary["rliable"][m]["auroc_iqm"] for m, _ in plot_models]
    los = [summary["rliable"][m]["auroc_iqm"] - summary["rliable"][m]["auroc_ci_lo"] for m, _ in plot_models]
    his = [summary["rliable"][m]["auroc_ci_hi"] - summary["rliable"][m]["auroc_iqm"] for m, _ in plot_models]
    axes[0].barh(ys, iqms, xerr=[los, his], capsize=2.5, color=[c for _, c in plot_models])
    axes[0].set_yticks(ys); axes[0].set_yticklabels([m for m, _ in plot_models], fontsize=8)
    axes[0].invert_yaxis(); axes[0].set_xlim(0.75, 0.96); axes[0].set_xlabel("AUROC IQM (↑ better)")
    axes[0].set_title("Aggregate AUROC IQM (95% CI)"); axes[0].grid(True, axis="x", alpha=0.3)

    tau_au = np.linspace(0.78, 0.93, 80)
    tau_br = np.linspace(0.055, 0.105, 80)
    for lbl, col, sty in [
        ("SNNv2_full_256k", "#dc2626", "-"),
        ("SNNv2_fc1_256k", "#f97316", "-."),
        ("SNNv1_rep_256k", "#64748b", "--"),
        ("GRU_rep_256k", "#2563eb", "-"),
        ("GRU_DERpp_256k", "#1d4ed8", ":"),
        ("MLP_DERpp_256k", "#16a34a", "--"),
        ("TCN_rep_256k", "#d97706", "--"),
    ]:
        va = np.concatenate([all_auroc_strata[lbl][c] for c in curricula])
        vb = np.concatenate([all_brier_strata[lbl][c] for c in curricula])
        axes[1].plot(tau_au, performance_profile(va, tau_au, True), sty, color=col, linewidth=2.0, label=lbl)
        axes[2].plot(tau_br, performance_profile(vb, tau_br, False), sty, color=col, linewidth=2.0, label=lbl)
    axes[1].set_title("Performance Profile: P(AUROC ≥ τ) (↑)"); axes[1].set_xlabel("Threshold τ"); axes[1].grid(True, alpha=0.3)
    axes[2].set_title("Performance Profile: P(Brier ≤ τ) (↑)"); axes[2].set_xlabel("Threshold τ"); axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(REPO_ROOT / "results" / "tier1_rliable_profiles.png", dpi=140)
    print("Saved results/tier1_rliable_profiles.png")

    # Plot 2: Reliability diagrams (Calibration curves)
    fig, ax = plt.subplots(figsize=(6.6, 6.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    rmap = [
        ("SNNv2_full_256k", "#dc2626", "o-"),
        ("SNNv2_DERpp_256k", "#7f1d1d", "D-"),
        ("SNNv1_rep_256k", "#64748b", "s--"),
        ("GRU_rep_256k", "#2563eb", "^-"),
        ("GRU_DERpp_256k", "#1d4ed8", "v:"),
        ("MLP_rep_256k", "#16a34a", "P--"),
        ("TCN_rep_256k", "#d97706", "X--"),
    ]
    for mn, col, sty in rmap:
        rd = summary["reliability"].get(mn)
        if rd:
            ax.plot(rd["conf"], rd["acc"], sty, color=col, linewidth=1.8, markersize=5.5, label=f"{mn} (ECE={rd['ece']:.3f})")
    ax.set_xlabel("Mean Predicted Collision Risk")
    ax.set_ylabel("Empirical Positive Risk Rate")
    ax.set_title("Calibration Reliability Diagram (ABCA, Seed 0, 10 Bins)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(True, alpha=0.3); ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(REPO_ROOT / "results" / "tier1_calibration_reliability.png", dpi=140)
    print("Saved results/tier1_calibration_reliability.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
