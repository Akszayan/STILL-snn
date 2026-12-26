#!/usr/bin/env python3
"""Live ML Worker for Level-2 closed-loop Nav2 MPPI experiments (runs in .venv).

Listens on Unix domain socket /tmp/still_worker.sock using 4-byte length-prefixed JSON
matching still_predictor_bridge/risk_bridge.py. Supports swapping Branch A (STILL SNN)
and Branch B (GRU ANN) with zero changes to ROS 2 or Nav2.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import socket
import struct
import sys
import time

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from still_ml.ann import GRURiskPredictor, OnlineGRUAgent
from still_ml.ann.baselines import MLPRiskPredictor, OnlineANNCLAgent
from still_ml.runners.run_level1_ann import load_env_splits, train_offline_init
from still_ml.runners.run_level1_compare import train_offline_init_snn
from still_ml.snn import (
    STILLOnlineAgent,
    STILLSpikingPredictor,
    STILLv2OnlineAgent,
    STILLv2SpikingPredictor,
    train_offline_init_snn_v2,
)


def _recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def build_agent(
    variant: str,
    ep_dir: pathlib.Path,
    seed: int,
    total_byte_budget: int,
    init_epochs: int,
    pos_weight: float = 1.5,
):
    splits = load_env_splits(ep_dir, ["A", "B", "C", "U"])
    x_dim = splits["A"]["x_train"].shape[1]
    y_dim = splits["A"]["y_train"].shape[1]
    pos_weight = float(pos_weight)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if variant in ("B4_MLP_replay", "B3_MLP_sgd"):
        model = MLPRiskPredictor(x_dim, 160, 108, y_dim)
        train_offline_init(model, splits["A"]["x_train"], splits["A"]["y_train"],
                           init_epochs, 2e-3, 32, pos_weight, "cpu", seed)
        if variant == "B3_MLP_sgd":
            return OnlineANNCLAgent(
                model, mode="online_replay", device="cpu", lr=8e-3,
                replay_max_bytes=0, pos_weight=pos_weight, seed=seed, optimizer_name="sgd",
            ), x_dim, y_dim
        mem0 = model.param_bytes() + model.state_bytes(1)
        rep_b = max(4096, total_byte_budget - mem0)
        return OnlineANNCLAgent(
            model, mode="online_replay", device="cpu", lr=1.5e-3,
            replay_max_bytes=rep_b, pos_weight=pos_weight, seed=seed, optimizer_name="adam",
        ), x_dim, y_dim

    if variant in ("B3_GRU_no_replay", "B4_GRU_replay", "B2_GRU_frozen", "B4g_GRU_gated", "GRU_rep_1M"):
        model = GRURiskPredictor(x_dim, 64, 64, y_dim)
        train_offline_init(model, splits["A"]["x_train"], splits["A"]["y_train"],
                           init_epochs, 2e-3, 32, pos_weight, "cpu", seed)
        mode_map = {
            "B2_GRU_frozen": "frozen",
            "B3_GRU_no_replay": "online_ft",
            "B4_GRU_replay": "online_replay",
            "GRU_rep_1M": "online_replay",
            "B4g_GRU_gated": "online_replay_gated",
        }
        if variant == "GRU_rep_1M":
            rep_b = 1_048_576
        else:
            mem0 = model.param_bytes() + model.state_bytes(1) + (32 if variant == "B4g_GRU_gated" else 0)
            rep_b = max(4096, total_byte_budget - mem0)
        return OnlineGRUAgent(model, mode=mode_map[variant], device="cpu", lr=1.5e-3,
                              replay_max_bytes=rep_b, pos_weight=pos_weight, seed=seed), x_dim, y_dim

    if variant in ("V2_no_replay", "V2_replay_256k", "V2_full_256k", "V2_full_1M"):
        model = STILLv2SpikingPredictor(x_dim, 160, 108, y_dim, timesteps=4, encoding="direct")
        train_offline_init_snn_v2(model, splits["A"]["x_train"], splits["A"]["y_train"],
                                  init_epochs, 2e-3, 32, pos_weight, "cpu", seed, use_tmc=True)
        cfg_map = {
            "V2_no_replay": ("still_v2_full", 0, True, True),
            "V2_replay_256k": ("local_replay", 250_000, False, False),
            "V2_full_256k": ("still_v2_full", 250_000, True, True),
            "V2_full_1M": ("still_v2_full", 1_048_576, True, True),
        }
        amode, rep_b, use_meta, use_agmp = cfg_map[variant]
        return STILLv2OnlineAgent(
            model, mode=amode, device="cpu", lr_local=3e-3,
            replay_max_bytes=rep_b, pos_weight=pos_weight,
            plastic_fc1=True, use_metaplasticity=use_meta,
            use_astrocyte_gate=use_agmp, use_local_rms=True,
            g_min=0.35, seed=seed,
        ), x_dim, y_dim

    if variant in ("B5_SNN_frozen", "B7_SNN_rep_only", "B8a_SNN_gate_only", "B8_STILL_loss"):
        model = STILLSpikingPredictor(x_dim, 160, 108, y_dim, timesteps=8, encoding="delta_rate")
        train_offline_init_snn(model, splits["A"]["x_train"], splits["A"]["y_train"],
                               init_epochs, 2e-3, 32, pos_weight, "cpu", seed)
        mode_map = {
            "B5_SNN_frozen": ("frozen", False, "loss"),
            "B7_SNN_rep_only": ("local_replay", False, "loss"),
            "B8a_SNN_gate_only": ("still_full", False, "loss"),
            "B8_STILL_loss": ("still_full", True, "loss"),
        }
        amode, use_homeo, nsrc = mode_map[variant]
        # Compute exact trace bytes so total bytes match GRU budget!
        probe = STILLOnlineAgent(model, mode=amode, device="cpu", replay_max_bytes=16384,
                                 use_homeostasis=use_homeo, novelty_source=nsrc, seed=seed)
        pm = probe.total_memory_bytes()
        rep_b = max(4096, total_byte_budget - pm["weights_bytes"] - pm["state_bytes"] - pm["metadata_bytes"])
        return STILLOnlineAgent(model, mode=amode, device="cpu", lr_local=4e-3,
                                replay_max_bytes=rep_b, pos_weight=pos_weight,
                                use_homeostasis=use_homeo, novelty_source=nsrc, seed=seed), x_dim, y_dim

    raise ValueError(f"Unknown variant: {variant}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--socket-path", default="/tmp/still_worker.sock")
    parser.add_argument("--ep-dir", default=str(REPO_ROOT / "results" / "episodes"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--total-byte-budget", type=int, default=391_000)
    parser.add_argument("--init-epochs", type=int, default=14)
    parser.add_argument("--pos-weight", type=float, default=1.5)
    parser.add_argument("--load-ckpt", default="", help="Load model+replay+gate state from a prior stage checkpoint")
    parser.add_argument("--save-ckpt", default="", help="Save adapted model+replay+gate state on clean exit")
    parser.add_argument("--freeze", action="store_true", help="Disable online adaptation (for A_return retention probe)")
    parser.add_argument("--stats-out", default="")
    args = parser.parse_args()

    agent, x_dim, y_dim = build_agent(
        args.variant, pathlib.Path(args.ep_dir), args.seed,
        args.total_byte_budget, args.init_epochs, pos_weight=args.pos_weight,
    )
    if args.load_ckpt:
        ck = torch.load(args.load_ckpt, map_location="cpu", weights_only=False)
        agent.model.load_state_dict(ck["model"])
        if hasattr(agent, "e_out") and "e_out" in ck:
            agent.e_out.copy_(ck["e_out"])
        if hasattr(agent, "e_fc2") and ck.get("e_fc2") is not None and agent.e_fc2 is not None:
            agent.e_fc2.copy_(ck["e_fc2"])
        for attr in ("a_in", "a_h1", "a_h2", "nu_out", "nu_h2", "nu_h1", "_rms_out", "_rms_h2", "_rms_h1"):
            if hasattr(agent, attr) and attr in ck:
                getattr(agent, attr).copy_(ck[attr])
        rep_src = getattr(agent, "replay", None) or getattr(agent, "replay_std", None)
        if rep_src is not None and ck.get("replay_size", 0) > 0:
            n_rep = int(ck["replay_size"])
            rep_src._x[:n_rep] = ck["replay_x"][:n_rep]
            rep_src._y[:n_rep] = ck["replay_y"][:n_rep]
            rep_src._size = n_rep
            rep_src._seen = int(ck.get("replay_seen", n_rep))
        if hasattr(agent, "optimizer") and "optimizer" in ck:
            try:
                agent.optimizer.load_state_dict(ck["optimizer"])
            except Exception:
                pass
        print(f"[worker:{args.variant}] Loaded checkpoint {args.load_ckpt} (replay={len(rep_src) if rep_src else 0})", flush=True)
    if args.freeze:
        print(f"[worker:{args.variant}] Online adaptation FROZEN (retention probe mode).", flush=True)
    mem = agent.total_memory_bytes()
    print(f"[worker:{args.variant}] Warm-started on Env A | total_bytes={mem['total_bytes']} | listening on {args.socket_path}", flush=True)

    sock_path = pathlib.Path(args.socket_path)
    if sock_path.exists():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    srv.settimeout(1.0)

    running = True
    def _stop(_sig, _frm):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    pred_lat_ms: list[float] = []
    adapt_lat_ms: list[float] = []
    gains: list[float] = []
    sparsities: list[float] = []
    n_pred = 0
    n_adapt = 0

    try:
        while running:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            print(f"[worker:{args.variant}] Client connected.", flush=True)
            with conn:
                conn.settimeout(1.0)
                while running:
                    try:
                        hdr = _recv_exact(conn, 4)
                    except socket.timeout:
                        continue
                    if hdr is None:
                        break
                    (length,) = struct.unpack("!I", hdr)
                    body = _recv_exact(conn, length)
                    if body is None:
                        break
                    req = json.loads(body.decode("utf-8"))
                    rtype = req.get("type")
                    resp: dict = {"ok": True}

                    if rtype == "predict":
                        x = np.asarray(req["x"], dtype=np.float32)[:x_dim]
                        t0 = time.perf_counter()
                        probs = agent.predict_step(x)
                        pred_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        n_pred += 1
                        if hasattr(agent, "last_sparsity"):
                            sparsities.append(float(agent.last_sparsity))
                        resp["risk_probs"] = probs.tolist()
                    elif rtype == "adapt":
                        if args.freeze:
                            resp["loss"] = 0.0
                            resp["frozen"] = True
                        else:
                            pair = np.asarray(req["pair"], dtype=np.float32)
                            xp, yp = pair[:x_dim], pair[x_dim : x_dim + y_dim]
                            t0 = time.perf_counter()
                            loss = agent.adapt_step(xp, yp)
                            adapt_lat_ms.append((time.perf_counter() - t0) * 1000.0)
                            n_adapt += 1
                            gains.append(float(getattr(agent, "last_gain", 1.0)))
                            resp["loss"] = float(loss)
                    elif rtype == "reset_state":
                        agent.reset_stream_state()
                        resp["reset"] = True
                    raw = json.dumps(resp).encode("utf-8")
                    conn.sendall(struct.pack("!I", len(raw)) + raw)
    finally:
        srv.close()
        if sock_path.exists():
            sock_path.unlink()
        if args.save_ckpt:
            cp = pathlib.Path(args.save_ckpt)
            cp.parent.mkdir(parents=True, exist_ok=True)
            payload = {"model": agent.model.state_dict(), "variant": args.variant, "seed": args.seed}
            if hasattr(agent, "e_out"):
                payload["e_out"] = agent.e_out.detach().cpu()
            if hasattr(agent, "e_fc2") and agent.e_fc2 is not None:
                payload["e_fc2"] = agent.e_fc2.detach().cpu()
            for attr in ("a_in", "a_h1", "a_h2", "nu_out", "nu_h2", "nu_h1", "_rms_out", "_rms_h2", "_rms_h1"):
                if hasattr(agent, attr):
                    payload[attr] = getattr(agent, attr).detach().cpu()
            rep_src = getattr(agent, "replay", None) or getattr(agent, "replay_std", None)
            if rep_src is not None:
                n_rep = len(rep_src)
                payload["replay_size"] = n_rep
                payload["replay_seen"] = int(rep_src._seen)
                payload["replay_x"] = rep_src._x[:n_rep].copy()
                payload["replay_y"] = rep_src._y[:n_rep].copy()
            if hasattr(agent, "optimizer"):
                payload["optimizer"] = agent.optimizer.state_dict()
            torch.save(payload, cp)
            print(f"[worker:{args.variant}] Saved checkpoint to {cp}", flush=True)
        if args.stats_out:
            stats = {
                "variant": args.variant,
                "seed": args.seed,
                "memory_bytes": mem,
                "num_predictions": n_pred,
                "num_adaptations": n_adapt,
                "predict_latency_ms": {
                    "p50": float(np.percentile(pred_lat_ms, 50)) if pred_lat_ms else 0.0,
                    "p95": float(np.percentile(pred_lat_ms, 95)) if pred_lat_ms else 0.0,
                    "p99": float(np.percentile(pred_lat_ms, 99)) if pred_lat_ms else 0.0,
                },
                "adapt_latency_ms": {
                    "p50": float(np.percentile(adapt_lat_ms, 50)) if adapt_lat_ms else 0.0,
                    "p99": float(np.percentile(adapt_lat_ms, 99)) if adapt_lat_ms else 0.0,
                },
                "mean_novelty_gain": float(np.mean(gains)) if gains else 1.0,
                "mean_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
            }
            pathlib.Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(args.stats_out).write_text(json.dumps(stats, indent=2))
            print(f"[worker:{args.variant}] Saved stats to {args.stats_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
