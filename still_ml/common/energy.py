"""Transparent Algorithm-Track modeled energy accounting (Horowitz ISSCC 2014, 45 nm, 0.9 V).

Always label outputs as MODELED (Algorithm Track), NOT measured physical hardware power.
System Track remains 'not reported (no physical neuromorphic hardware measured)'.
"""

from __future__ import annotations

from dataclasses import dataclass

# Mark Horowitz, ISSCC 2014 (45 nm, 0.9 V) reference constants (relative ratios only!)
HOROWITZ_45NM_PJ = {
    "int8_add": 0.03,
    "int8_mul": 0.20,
    "int8_mac": 0.23,
    "int32_add": 0.10,
    "int32_mul": 3.10,
    "fp16_mac": 1.50,
    "fp32_mac": 4.60,
    "sram_8kb_64b": 10.0,
    "sram_32kb_64b": 20.0,
    "sram_1mb_64b": 100.0,
    "dram_64b": 1300.0,
    "sram_leak_mw_per_mb": 100.0,
}


def break_even_sparsity(e_mac_pj: float, e_ac_pj: float, timesteps: int) -> float:
    """Minimum activation sparsity below which a T-timestep SNN exceeds dense ANN arithmetic energy."""
    return 1.0 - (float(e_mac_pj) / (float(timesteps) * float(e_ac_pj)))


@dataclass(frozen=True)
class EnergyBreakdown:
    label: str
    mode: str  # "Modeled (Algorithm Track)"
    arithmetic_uj: float
    weight_fetch_uj: float
    leakage_uj: float
    dynamic_total_uj: float
    total_with_leakage_uj: float
    system_track_status: str = "System Track: not reported (no physical neuromorphic hardware measured)"


def model_layer_energy(
    label: str,
    num_synapses: int,
    bytes_per_weight: int,
    arith_ops: int,
    e_op_pj: float,
    num_64b_reads: int,
    e_read_pj: float,
    inference_window_ms: float = 1.0,
    sram_mb_active: float = 0.0,
    extra_write_reads_64b: int = 0,
) -> EnergyBreakdown:
    """Compute modeled microjoules for one layer inference (and optional plastic R/W traffic)."""
    arith_uj = (arith_ops * e_op_pj) * 1e-6
    fetch_uj = ((num_64b_reads + extra_write_reads_64b) * e_read_pj) * 1e-6
    # 100 mW/MB * MB * ms = 100 * MB * ms uJ (since 1 mW * 1 ms = 1 uJ)
    leak_uj = HOROWITZ_45NM_PJ["sram_leak_mw_per_mb"] * sram_mb_active * inference_window_ms
    dyn = arith_uj + fetch_uj
    return EnergyBreakdown(
        label=label,
        mode="Modeled (Algorithm Track — Horowitz 45 nm, 0.9 V ratios, NOT measured)",
        arithmetic_uj=arith_uj,
        weight_fetch_uj=fetch_uj,
        leakage_uj=leak_uj,
        dynamic_total_uj=dyn,
        total_with_leakage_uj=dyn + leak_uj,
    )
