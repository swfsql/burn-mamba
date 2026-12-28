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
- srf / mrf: the rotated fraction of the state rank, per stage / main
  (fallback: rf)
- rr: the bound of one rotation micro-step, rr * pi * dt, for each kind
- rinit: rotation_init_scale (1.0: the standard in_proj init)
- mgr / emgr / dmgr / mmgr: Multi-Gate stream count (0 = Standard)
- mgr_depth: 0 | 1 (apply MultiGateResidualConfig::depth_init_bias(L))
- mgr_pvl: 0 | 1 (per_virtual_layer on MultiGate)
- sng / mng: ngroups per stage / main
- alphas_end + anneal=<start>:<end>: cosine anneal of the per-stage ratio
  weights from `alphas` to `alphas_end` over those training steps (both keys
  or none; the JSON keys are written only when set)

The rotation fields of a Mamba-3 block:
- rotation: a `RotationConfig`, `{"Blocks": [rotor, quaternion, complex,
  real]}`. The rotation kind gets floor(state_rank * fraction), rounded down
  to even, of the state dims, in whole blocks (4 dims for Quaternion4D and
  Rotor4D, 2 for Complex2D). Real1D takes the rest. gen.py exits if the dims
  are not whole blocks.
- rotation_range: rr for Complex2D and Real1D, rr / 2 for Quaternion4D and
  Rotor4D (Rust bounds a quaternion micro-step by 2 * rotation_range * pi * dt).
- rotation_sharing: the Rust default (PerHead for the quaternion kinds,
  Shared for Complex2D).

The `model` is a `MambaHybridHNetVocabNetConfig` (see "Hybrid configs" in
examples/hnet-stories/README.md). A Mamba-3 block is `{"Left": …}`, and a
softmax attention block is `{"Right": …}`. Each stage writes `{"encoder":
[..], "decoder": [..]}` in `stage_blocks`, and the main stack writes
`main_blocks`. A stack with no inserted layer writes one block config for all
its real layers.

Inserted layers:
- att=<slots>: one causal softmax attention layer at each slot.
- ctl=<slots>: one extra Mamba-3 layer at each slot, for the param control.
  It is the Mamba block of its stack, with these overrides when set: ce=
  (expand), cr= (state rank), cp= (head dim). Its rotation keeps the block
  counts of the stack (the fraction applies to the state rank of the
  stack). Give att= or ctl=, not both.
- A slot is <stack>@<pos>, and a list of slots is comma-separated:
  - <stack>: e<s> (the encoder of stage s), d<s> (the decoder of stage s) or
    m (the main stack). s counts from 0, outermost first.
  - <pos>: the count of Mamba virtual layers before the new layer. 0 is
    first, end is last, and mid is after floor(n/2) of the n Mamba virtual
    layers. Slots with the same position keep their order. The count ignores
    the other inserted layers: on main [0, 1, 0, 1], m@1,m@2 gives
    [0, 2, 1, 3, 0, 1].
- Presets (they need S=2):
  - mirror = e0@end,d0@0,e1@end,d1@0,m@mid (softmax attention last in each
    encoder, first in each decoder),
  - cartesia = e0@0,d0@end,e1@0,d1@end,m@mid (softmax attention first in
    each encoder, last in each decoder).
- The k Mamba real layers of a stack keep the indices 0..k. Each inserted
  layer gets the next real index (k, k+1, …). The layer schedule is the
  Mamba sequence (Cyclic, Stretched or custom) with the new indices at their
  slots, written as [n_virtual, {"Custom": [..]}]. A sequence 0..n_real
  writes null.
- ainb=mamba (default): the Multi-Gate init bias (mgr_depth=1) counts the
  Mamba virtual layers only. So the Mamba layers start as in the config with
  no inserted layer. ainb=recompute counts each virtual layer, the inserted
  ones too. The choice of Standard residuals (one virtual layer) counts each
  virtual layer.
- suntie / muntie: auto reads the Mamba layer counts. "Norm" in the untied
  list of a stack covers each virtual layer, the inserted ones too.

Softmax attention settings (one value for each softmax attention layer):
- ah: the heads. The head dim is the width of the stack / ah.
- acap: default_attention_capacity and default_max_window. It must cover the
  longest training sequence plus start, rounded up to cmult. The longest
  training sequence is the largest bucket (or seq * runlen with no buckets),
  or a training sample of SAMPLE_CHARS if it is longer. gen.py exits if acap
  is smaller: 4160 + 4 -> 4192 for the champion recipe.
- arw: the rotary width. Empty gives the whole head dim.
- atheta: the base of the rotary frequencies.
- abias: 0 | 1, the biases of the 4 projections.
- asw: the sliding window. Empty gives global softmax attention.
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
    rf=1.0, rr=2.0, rinit=1.0, trap="HorizontalCarryOver", bias=1, onorm=1, mlpmul=32,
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
    # inserted layers (see the docstring): slots or a preset, the init-bias rule
    att="", ctl="", ainb="mamba",
    # softmax attention settings
    ah=4, acap=4224, arw="", atheta=10000.0, abias=1, asw="",
    # Mamba-control overrides (empty: the value of the stack)
    ce="", cr="", cp="",
)

# The characters of a training sample (`sample_chars` of training_config.json).
SAMPLE_CHARS = 400

PRESETS = {
    "mirror": "e0@end,d0@0,e1@end,d1@0,m@mid",
    "cartesia": "e0@0,d0@end,e1@0,d1@end,m@mid",
}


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


ROTATION_KINDS = ("Rotor4D", "Quaternion4D", "Complex2D", "Real1D")
BLOCK_DIMS = {"Rotor4D": 4, "Quaternion4D": 4, "Complex2D": 2, "Real1D": 1}
QUATERNION_KINDS = ("Rotor4D", "Quaternion4D")


def rotation(rot, rf, r):
    """The `RotationConfig` of `rot` over the fraction `rf` of the state rank `r`."""
    if rot not in ROTATION_KINDS:
        sys.exit(f"rotation {rot}: give one of {', '.join(ROTATION_KINDS)}")
    counts = [0, 0, 0, -1]
    if rot == "Real1D":
        return {"Blocks": counts}
    dims = int(r * rf)
    dims -= dims % 2
    bd = BLOCK_DIMS[rot]
    if dims == 0 or dims % bd:
        sys.exit(f"{rot} with fraction {rf} of state rank {r}: {dims} dims is not a positive count "
                 f"of whole {bd}-dim blocks")
    k = ROTATION_KINDS.index(rot)
    if dims == r:
        counts = [0, 0, 0, 0]
        counts[k] = -1
    else:
        counts[k] = dims // bd
    return {"Blocks": counts}


def block(a, d, r, p, e, m, ng, rot, rf, untie=0, u=1, bc=0, rot_rank=None):
    """A Mamba-3 block. `rot_rank` (default `r`) is the state rank that sets the rotated dims."""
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
        "has_outproj_norm": bool(a["onorm"]),
        "rotation": rotation(rot, rf, r if rot_rank is None else rot_rank),
        "rotation_range": float(a["rr"]) / (2.0 if rot in QUATERNION_KINDS else 1.0),
        "rotation_sharing": {"rotor": "PerHead", "quaternion": "PerHead", "complex": "Shared"},
        "rotation_init_scale": float(a["rinit"]),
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


def applied(sched, virtual, layers):
    """The real index of each applied layer, as burn-stack's `Schedule::real_idx` gives it."""
    if virtual in (0, layers):
        return list(range(layers))
    if sched == "Cyclic":
        return [i % layers for i in range(virtual)]
    if sched == "Stretched":
        return [i * layers // virtual for i in range(virtual)]
    return schedule(sched, virtual, layers)["Custom"]


def opt_int(a, key, default=None):
    """The int of the key `key`, or `default` when the value is empty."""
    return int(a[key]) if str(a[key]) else default


def slots(a):
    """The key of the inserted layers ("att", "ctl" or None) and {stack: [pos, ...]}."""
    if str(a["att"]) and str(a["ctl"]):
        sys.exit(f"att={a['att']} and ctl={a['ctl']}: give att= or ctl=, not both")
    inserted = "att" if str(a["att"]) else ("ctl" if str(a["ctl"]) else None)
    if inserted != "ctl" and any(str(a[k]) for k in ("ce", "cr", "cp")):
        sys.exit("ce=, cr= and cp= set the layers of ctl=: give ctl= too")
    if inserted is None:
        return None, {}
    spec = str(a[inserted])
    if spec in PRESETS:
        if a["S"] != 2:
            sys.exit(f"{inserted}={spec}: the preset names stages 0 and 1, so it needs S=2 (S={a['S']})")
        spec = PRESETS[spec]
    out = {}
    for slot in spec.split(","):
        stack_name, sep, pos = slot.partition("@")
        stage_ok = stack_name == "m" or (
            stack_name[:1] in ("e", "d") and stack_name[1:].isdigit() and int(stack_name[1:]) < a["S"])
        if not (sep and stage_ok and (pos in ("mid", "end") or pos.isdigit())):
            sys.exit(f"{inserted}={a[inserted]}: the slot {slot} is not <stack>@<pos> with <stack> e<s>, d<s> "
                     f"or m (s < S={a['S']}) and <pos> a count, mid or end")
        out.setdefault(stack_name, []).append(pos)
    return inserted, out


def insert(mamba, layers, name, positions):
    """The Mamba sequence `mamba` with the real indices layers, layers+1, … at `positions`."""
    n = len(mamba)
    counts = []
    for pos in positions:
        count = {"end": n, "mid": n // 2}.get(pos)
        count = int(pos) if count is None else count
        if count > n:
            sys.exit(f"the slot {name}@{pos}: the stack {name} has {n} Mamba virtual layers, so <pos> is at most {n}")
        counts.append(count)
    seq = []
    for i in range(n + 1):
        seq += [layers + j for j, count in enumerate(counts) if count == i]
        seq += mamba[i:i + 1]
    return seq


def attention(a, d):
    """A CausalSoftmaxAttentionConfig of width `d`, with each field that Rust writes."""
    if d % a["ah"]:
        sys.exit(f"ah={a['ah']}: the heads must divide the width {d} of the stack")
    return {
        "attention": {
            "d_model": d, "n_heads": a["ah"],
            "default_max_window": a["acap"], "default_attention_capacity": a["acap"],
            "scale": None, "softcap": None,
            "rotary_width": opt_int(a, "arw"),
            "query_bias": bool(a["abias"]), "key_bias": bool(a["abias"]),
            "value_bias": bool(a["abias"]), "output_bias": bool(a["abias"]),
            "initializer": {"KaimingUniform": {"gain": 1.0 / math.sqrt(3.0), "fan_out_only": False}},
            "rotary_theta": float(a["atheta"]),
        },
        "sliding_window": opt_int(a, "asw"),
    }


def check_acap(a):
    """Exit unless acap covers the longest training sequence (see the docstring)."""
    if a["buckets"]:
        longest, what = max(int(s) for s in a["buckets"].split(",")), "the largest bucket"
    else:
        longest, what = a["seq"] * a["runlen"], "seq * runlen"
    if SAMPLE_CHARS > longest:
        longest, what = SAMPLE_CHARS, "a training sample"
    need = -(-(longest + a["start"]) // a["cmult"]) * a["cmult"]
    if a["acap"] < need:
        sys.exit(f"acap={a['acap']}: the longest training sequence needs {need} ({what}: {longest} "
                 f"characters, plus start={a['start']}, rounded up to cmult={a['cmult']})")


def stack(a, d, layers, mlp, mgr, virtual=0, untie=0, sched="Cyclic", name="", stack_slots=None):
    positions = (stack_slots or {}).get(name, [])
    mamba = applied(sched, virtual, layers)
    seq = insert(mamba, layers, name, positions)
    n_real, n_applied = layers + len(positions), len(seq)
    if mgr == 0 or n_applied <= 1:
        residuals = "Standard"
    else:
        n_mix = (n_applied if a["ainb"] == "recompute" else len(mamba)) - (mgr - 1)
        ib = depth_init_bias(n_mix) if (a["mgr_depth"] and n_mix > 0) else 0.0
        residuals = {"MultiGate": {
            "n_stream": mgr,
            "init_bias": ib,
            "init_bias_offset": 0.0,
            "per_virtual_layer": bool(a["mgr_pvl"]),
        }}
    if not positions:
        virtual_layers = None if virtual in (0, layers) else [virtual, schedule(sched, virtual, layers)]
    else:
        virtual_layers = None if seq == list(range(n_real)) else [n_applied, {"Custom": seq}]
    return {
        "n_real_layers": n_real,
        "n_virtual_layers": virtual_layers,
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
    if a["ainb"] not in ("mamba", "recompute"):
        sys.exit(f"ainb={a['ainb']}: give mamba or recompute")
    inserted, stack_slots = slots(a)
    if inserted == "att":
        check_acap(a)

    def blocks(name, layers, d, r, p, e, *rest):
        """The block list of the stack `name`: one Mamba config, or one for each real layer.
        `rest` holds the other arguments of `block` after `e`."""
        mamba = {"Left": block(a, d, r, p, e, *rest)}
        positions = stack_slots.get(name, [])
        if not positions:
            return [mamba]
        if inserted == "att":
            extra = {"Right": attention(a, d)}
        else:
            extra = {"Left": block(a, d, opt_int(a, "cr", r), opt_int(a, "cp", p), opt_int(a, "ce", e), *rest,
                                   rot_rank=r)}
        return [mamba] * layers + [extra] * len(positions)

    stages = [
        {
            "encoder": stack(a, ds[s], enc[s], mlps[s], emgrs[s], evs[s], bool(sunties[s]), escheds[s],
                             f"e{s}", stack_slots),
            "decoder": stack(a, ds[s], dec[s], mlps[s], dmgrs[s], dvs[s], bool(sunties[s]), dscheds[s],
                             f"d{s}", stack_slots),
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
    main = stack(a, a["md"], a["mL"], a["mmlp"], a["mmgr"], a["mV"], bool(muntie), a["msched"],
                 "m", stack_slots)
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
                {
                    half: blocks(f"{half[0]}{s}", layers[s], ds[s], rs[s], ps[s], es[s], ms[s], ngs[s],
                                 rots[s], srfs[s], sunties[s], us[s], int(a["subc"]))
                    for half, layers in (("encoder", enc), ("decoder", dec))
                }
                for s in range(S)
            ],
            "main_blocks": blocks("m", a["mL"], a["md"], a["mr"], a["mp"], a["me"], a["mm"], a["mng"],
                                  a["mrot"], mrf, muntie, a["mu"]),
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
        "valid_stories": a["vstories"], "sample_chars": SAMPLE_CHARS,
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
