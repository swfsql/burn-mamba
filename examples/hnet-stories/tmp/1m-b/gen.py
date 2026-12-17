#!/usr/bin/env python3
"""Write cfg/<name>/{model,training}_config.json for a modern H-Net run (1m-b).

usage: gen.py <name> k=v ...   (the keys and their defaults: DEFAULTS)

Per-stage keys accept one value or `/` separated values (outermost first).
Supports all current burn-stack H-Net & Mamba-3 fields:
- rmode: Start | End (per stage)
- rkind: Cosine | Predictor (per stage)
- ismooth: 0 | 1 (learnable_init_smooth, per stage)
- flast: 0 | 1 (force_last, per stage)
- fstart: 0 | 1 (force_end_on_start on vocab network)
- srot / mrot: Real1D | Complex2D | Quaternion4D | Rotor4D
- srf / mrf: rotation_fraction per stage / main (fallback: rf)
- mgr / emgr / dmgr / mmgr: Multi-Gate stream count (0 = Standard)
- mgr_depth: 0 | 1 (apply MultiGateResidualConfig::depth_init_bias(L))
- mgr_pvl: 0 | 1 (per_virtual_layer on MultiGate)
- sng / mng: ngroups per stage / main
- alphas_end + anneal=<start>:<end>: cosine anneal of the per-stage ratio
  weights from `alphas` to `alphas_end` over those training steps (both keys
  or none; the JSON keys are written only when set)
"""
import json
import math
import os
import sys

from lrseq import HERE, stage

DEFAULTS = dict(
    # stages (per-stage lists with `/`)
    S=2, d="64/96", enc="1/1", dec="1/1", r="64/64", p="16/16", e="2/2",
    sm="1", sng="1", smlp="0",
    mgr="0", emgr="", dmgr="", N="4/2", srot="Complex2D", srf="", su="1",
    eV="2/2", dV="2/2", esched="Cyclic", dsched="Cyclic", suntie="auto", subc=0,
    # H-Net routing controls (Cartesia / causal router)
    rmode="End", rkind="Cosine", ismooth="0", flast="0", fstart=0, gd="0", wproj=0,
    # MGR controls
    mgr_depth=0, mgr_pvl=0,
    # main stack
    md=160, mL=4, mV=8, mr=64, mp=16, me=2, mm=1, mng=1, mu=1, mmlp=0, mmgr=4,
    mrot="Complex2D", mrf="", muntie="auto", msched="Cyclic",
    # shared block defaults
    rf=1.0, rr=2.0, trap="HorizontalCarryOver", bias=1, onorm=1, mlpmul=32,
    # network & H-Net recipe
    tie=0, start=2, init="ref", alpha=0.3, alphas="", cab=0.0, lrm="auto", cmult=32, smooth=64,
    # ratio-weight cosine anneal: alphas -> alphas_end over steps anneal=<start>:<end>
    alphas_end="", anneal="",
    # training
    bs=10, seq=1024, lr=4e-3, warm=128, stages="4630:1e-3,8000-12000:5e-4",
    wd=0.1, muon=1,
    stories=262144, vstories=256, epochs=1000, frontier="always", seed=0,
    workers=2, runlen=1,
    buckets="1024,1536,2048,3072,4160", bchars=7450,
)


def per_stage(a, key, kind):
    vals = [kind(v) for v in str(a[key]).split("/")]
    if len(vals) == 1:
        vals = vals * a["S"]
    if len(vals) < a["S"]:
        sys.exit(f"{key}={a[key]}: {len(vals)} values for {a['S']} stages")
    return vals[: a["S"]]


def depth_init_bias(n_mixing_layers):
    # Matches MultiGateResidualConfig::depth_init_bias(L):
    # beta_0(L) = sigmoid(-3.0) * sqrt(21.0 / L), clamped to (1e-6, 1-1e-6), logit(beta_0).
    if n_mixing_layers <= 0:
        return 0.0
    sig_m3 = 1.0 / (1.0 + math.exp(3.0))
    beta = sig_m3 * math.sqrt(21.0 / float(n_mixing_layers))
    beta = min(max(beta, 1e-6), 1.0 - 1e-6)
    return math.log(beta / (1.0 - beta))


def block(a, d, r, p, e, m, ng, rot, rf, untie=0, u=1, bc=0):
    if untie == "light":
        untied = ["DtBias", "D", "BNorm", "CNorm", "OutNorm"] + (["BBias", "CBias"] if bc else [])
    elif untie:
        untied = ["InProjTail", "DtBias", "D", "BNorm", "CNorm", "OutNorm"] + (["BBias", "CBias"] if bc else [])
    else:
        untied = []
    return {"Mamba3": {
        "d_model": d, "state_rank": r, "expand": e, "per_head_dim": p,
        "ngroups": ng, "mimo_rank": m, "micro_steps": u, "tap_pattern": a["trap"],
        "gain": "Projected", "kalman_kappa_init": 0.01, "tropical": "None",
        "a_floor": 0.0001, "dt_min": 0.001, "dt_max": 0.1,
        "dt_init_floor": 0.0001, "dt_limit": [0.0, 65504.0],
        "has_proj_bias": bool(a["bias"]),
        "rotation_fraction": rf, "has_outproj_norm": bool(a["onorm"]),
        "rotation": rot, "rotation_range": a["rr"],
        "siso_specialization": True, "siso_specialization_decode": True,
        "untied": untied,
    }}


def init(a):
    if a["init"] == "burn":
        return None
    return {
        "std": 0.02, "zero_bias": True,
        "residual_paths": ["out_proj.weight", "mlp.fc2.weight"],
        "residual_depth": None,
    }


def schedule(sched, virtual, layers):
    if sched in ("Cyclic", "Stretched"):
        return sched
    idx = [int(i) for i in sched.split(",")]
    if len(idx) != virtual or not all(0 <= i < layers for i in idx):
        sys.exit(f"sched={sched}: needs {virtual} real layers in 0..{layers}")
    return {"Custom": idx}


def stack(a, d, layers, mlp, mgr, virtual=0, untie=0, sched="Cyclic"):
    n_applied = layers if virtual in (0, layers) else virtual
    if mgr == 0 or n_applied <= 1:
        residuals = "Standard"
    else:
        n_mix = n_applied - (mgr - 1)
        ib = depth_init_bias(n_mix) if (a["mgr_depth"] and n_mix > 0) else 0.0
        residuals = {"MultiGate": {
            "n_stream": mgr,
            "init_bias": ib,
            "init_bias_offset": 0.0,
            "per_virtual_layer": bool(a["mgr_pvl"]),
        }}
    return {
        "n_real_layers": layers,
        "n_virtual_layers": None if virtual in (0, layers) else [virtual, schedule(sched, virtual, layers)],
        "grad_horizon": None, "class_latents": [],
        "ignore_first_residual": False, "ignore_last_residual": False,
        "residuals": residuals,
        "mlp": None if mlp == 0 else {
            "d_model": d, "d_intermediate": mlp, "multiple_of": a["mlpmul"],
            "has_proj_bias": False},
        "untied": (["Norm"] + (["Norm2"] if mlp else [])) if untie else [],
        "init": init(a),
    }


def model(a):
    S = a["S"]
    ds = per_stage(a, "d", int)
    enc, dec = per_stage(a, "enc", int), per_stage(a, "dec", int)
    rs, ps, es = per_stage(a, "r", int), per_stage(a, "p", int), per_stage(a, "e", int)
    ms, ngs, mlps = per_stage(a, "sm", int), per_stage(a, "sng", int), per_stage(a, "smlp", int)
    mgrs, targets = per_stage(a, "mgr", int), per_stage(a, "N", float)
    emgrs = per_stage(a, "emgr", int) if str(a["emgr"]) else mgrs
    dmgrs = per_stage(a, "dmgr", int) if str(a["dmgr"]) else mgrs
    rots, us = per_stage(a, "srot", str), per_stage(a, "su", int)
    srfs = per_stage(a, "srf", float) if str(a["srf"]) else [float(a["rf"])] * S
    mrf = float(a["mrf"]) if str(a["mrf"]) else float(a["rf"])
    evs, dvs = per_stage(a, "eV", int), per_stage(a, "dV", int)
    escheds, dscheds = per_stage(a, "esched", str), per_stage(a, "dsched", str)
    rmodes = per_stage(a, "rmode", str)
    rkinds = per_stage(a, "rkind", str)
    ismooths = [bool(x) for x in per_stage(a, "ismooth", int)]
    flasts = [bool(x) for x in per_stage(a, "flast", int)]
    gds = [bool(x) for x in per_stage(a, "gd", int)]

    sunties = [
        (evs[s] not in (0, enc[s]) or dvs[s] not in (0, dec[s]))
        if a["suntie"] == "auto" else ("light" if a["suntie"] == "light" else bool(int(a["suntie"])))
        for s in range(S)
    ]
    stages = [
        {
            "encoder": stack(a, ds[s], enc[s], mlps[s], emgrs[s], evs[s], bool(sunties[s]), escheds[s]),
            "decoder": stack(a, ds[s], dec[s], mlps[s], dmgrs[s], dvs[s], bool(sunties[s]), dscheds[s]),
            "routing_mode": rmodes[s],
            "router_kind": rkinds[s],
            "learnable_init_smooth": ismooths[s],
            "force_last": flasts[s],
            "downsample_grad": "None",
            "gated_dechunk": gds[s],
        }
        for s in range(S)
    ]
    muntie = (
        a["mV"] not in (0, a["mL"])
        if a["muntie"] == "auto"
        else ("light" if a["muntie"] == "light" else bool(int(a["muntie"])))
    )
    main = stack(a, a["md"], a["mL"], a["mmlp"], a["mmgr"], a["mV"], bool(muntie), a["msched"])
    if a["lrm"] == "auto":
        lrm = [math.sqrt(a["md"] / ds[s] * math.prod(targets[s:])) for s in range(S)] + [1.0]
    else:
        lrm = [float(v) for v in str(a["lrm"]).split("/")]
        if len(lrm) != S + 1:
            sys.exit(f"lrm={a['lrm']}: needs {S + 1} values")
    head_init = None if a["init"] == "burn" else {
        "std": 0.02, "zero_bias": True, "residual_paths": [], "residual_depth": None
    }
    ratio_weights = per_stage(a, "alphas", float) if str(a["alphas"]) else None
    anneal = {}
    if str(a["alphas_end"]) or str(a["anneal"]):
        if not (str(a["alphas_end"]) and str(a["anneal"]) and ratio_weights):
            sys.exit("alphas_end= and anneal=<start>:<end> need each other and alphas=")
        steps = [int(v) for v in str(a["anneal"]).split(":")]
        if len(steps) != 2 or steps[0] >= steps[1]:
            sys.exit(f"anneal={a['anneal']}: needs <start>:<end> with start < end")
        anneal = {"ratio_weights_end": per_stage(a, "alphas_end", float), "ratio_anneal_steps": steps}
    return {
        "model": {
            "shape": {
                "hnet": {
                    "stages": stages, "main": main,
                    "chunk_multiple": a["cmult"], "smooth_scan_block": a["smooth"],
                    "width_proj": bool(a["wproj"]),
                },
                "vocab_size": 48, "pad_vocab_size_multiple": 1,
                "missing_lm_head": bool(a["tie"]), "head_init": head_init,
                "n_start_embeddings": a["start"],
                "force_end_on_start": bool(a["fstart"]),
            },
            "stage_blocks": [
                block(a, ds[s], rs[s], ps[s], es[s], ms[s], ngs[s], rots[s], srfs[s],
                      sunties[s], us[s], int(a["subc"]))
                for s in range(S)
            ],
            "main_block": block(
                a, a["md"], a["mr"], a["mp"], a["me"], a["mm"], a["mng"], a["mrot"], mrf,
                muntie, a["mu"],
            ),
        },
        "ratio_targets": targets,
        "ratio_weight": a["alpha"],
        "ratio_weights": ratio_weights,
        **anneal,
        "cab_weight": float(a["cab"]),
        "lr_multipliers": lrm,
    }


def training(a):
    muon = None if not a["muon"] else {
        "weight_decay": {"penalty": a["wd"]},
        "momentum": {"momentum": 0.95, "dampening": 0.0, "nesterov": True},
        "ns_coefficients": [3.4445, -4.775, 2.0315], "epsilon": 1e-7,
        "ns_steps": 5, "adjust_lr_fn": "MatchRmsAdamW",
    }
    seq = [{"from": 0, "lr": {"Linear": {"start": 0.0, "end": a["lr"], "training_steps": a["warm"]}}}]
    for st in (st for st in a["stages"].split(",") if st):
        span, lr = st.split(":")
        start, segment = stage(seq, span, float(lr))
        if start <= seq[-1]["from"]:
            sys.exit(f"the stages must start in order: {a['stages']}")
        seq.append(segment)
    frontier = "Always" if a["frontier"] in ("always", 0) else {
        "Bits": {"max_bits": float(a["frontier"])}
    }
    return {
        "training": {
            "optimizer": {
                "fallback": {"AdamW": {
                    "grad_clipping": {"Value": 1.0}, "beta_1": 0.9,
                    "beta_2": 0.999, "epsilon": 8.1584695e-8,
                    "weight_decay": a["wd"], "cautious_weight_decay": True,
                    "amsgrad": False,
                }},
                "muon": muon,
            },
            "num_epochs": a["epochs"], "batch_size": a["bs"],
            "num_workers": a["workers"],
            "lr": {"Chain": seq},
            "seed": a["seed"],
        },
        "seq_len": a["seq"], "run_len": a["runlen"],
        "frontier": frontier, "train_stories": a["stories"],
        "valid_stories": a["vstories"], "sample_chars": 400,
        "sample_temperature": 0.8, "pack": None,
        "bucketing": None if not a["buckets"] else {
            "buckets": [int(s) for s in a["buckets"].split(",")],
            "batch_chars": a["bchars"], "probe": 0,
        },
    }


def parse(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return None if v == "None" else v


def main():
    name, kv = sys.argv[1], sys.argv[2:]
    a = dict(DEFAULTS)
    for item in kv:
        k, v = item.split("=", 1)
        if k not in a:
            sys.exit(f"unknown key {k}")
        a[k] = v if isinstance(DEFAULTS[k], str) else parse(v)
    out = os.path.join(HERE, "cfg", name)
    os.makedirs(out, exist_ok=True)
    for fname, obj in (("model_config.json", model(a)),
                       ("training_config.json", training(a))):
        with open(os.path.join(out, fname), "w") as f:
            json.dump(obj, f, indent=2)
    with open(os.path.join(out, "args.txt"), "w") as f:
        f.write(" ".join(kv) + "\n")
    print(out)


if __name__ == "__main__":
    main()
