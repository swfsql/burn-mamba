# 05: Load probe for the 2.72 GB checkpoint

Type: task

Status: resolved

Map: `../map.md`

## Question

Can the `store_load` path of burn-mamba-example load the f32 `hnet_1stage_L`
file natively on this machine? What are the peak RAM and the load time?

- This machine has a soft cap of about 10 GB of RAM. The commands do not always
  show it. A model takes more memory when it is loaded than its file size.
- Ask the user before you download, load or run the full file.
- Before the probe, estimate the peak memory of the load. Count each copy: the
  file bytes, the cast to f32 and the module parameters.
- Record the facts that the f16/bf16 fog depends on.

## Answer

Yes. The f32 file loads natively, with a peak anon memory of 2.70 GiB and a
peak RSS of 4.80 GiB. The load takes 11.2 s. The cgroup cap is 10 GiB, so the
f32 load has about 7 GiB of headroom for the KV caches and the activations.

**How the probe ran** (2026-12-17). No hnet module exists yet, so a throwaway
probe (`tmp/hnet-1stage-l/load-probe/`) does the work of `Applier` without a
module. It uses burn 0.22.1 (`flex`), `SafetensorsStore::from_file`, one copy
of each tensor out of the map, the byte transpose of `PyTorchToBurnAdapter` on
each 2-D non-embedding weight (108 of 214), and one `Tensor::from_data` for
each tensor. It keeps all the tensors until the end. It fetched the file with
the hub client of burn-mamba-example (`src/common/hub/sync.rs` at `120d533`).
The file is now in the hub cache of this machine, so the example reuses it.

**Measured** (`/proc/self/status`):

| Phase | Time | VmHWM | RssAnon | RssFile |
|---|---|---|---|---|
| fetch (hub, cold) | 270.7 s | | | |
| after the load | 11.17 s | 4.80 GiB | 2.70 GiB | 1.97 GiB |
| after the store drop | 11.32 s | 4.80 GiB | 2.70 GiB | 0.00 GiB |

- The anon memory matches the estimate: 2.53 GiB of parameters plus about
  0.17 GiB. `Tensor::from_data` on `flex` keeps no second copy.
- The mapped file pages go when the store drops. The kernel can reclaim them
  before that.
- The load read a warm page cache, because the fetch had just written the
  file. A load from a cold cache adds the disk read of 2.72 GB.
- The cgroup `memory.peak` is a record from earlier work (10.69 GB), so it
  does not measure this probe.

**Facts for the f16/bf16 fog.**

- The checkpoint has only F32 tensors. The repo has no f16 or bf16 file:
  `main` has only `pytorch_model.bin`, and `refs/pr/1` adds only
  `model.safetensors` (F32).
- The f32 load fits, so f16 or bf16 is not necessary to load the model on the
  CPU.
- An f16 or bf16 load goes through `FloatCastAdapter`, from the same F32 file.
  Estimate: 1.27 GiB of parameters. Each cast adds a transient copy of at most
  48 MiB (f32) and 24 MiB (f16). The mapped file is still at most 2.53 GiB.
- The remaining reasons for f16 or bf16: a GPU backend with small VRAM, and
  the size of the KV caches of the main stack (see the attention-cost fog).

## Comments

### Estimate before the probe (2026-12-17)

**Facts from the file.** The header of `model.safetensors` at `refs/pr/1`
(a range read of 26,992 bytes) gives these facts:

- The file has 2,717,648,240 bytes and 214 tensors.
- All tensors are F32. The total is 679,405,312 elements (2.53 GiB of f32).
- The largest tensor is `main_network.layers.N.mlp.fc1.weight` `[8192, 1536]`
  (48 MiB), a fused gate-and-up projection.

**Facts from the machine.**

- The cgroup has a hard cap: `memory.max` is 10 GiB, and `memory.high` is
  `max`. `memory.swap.max` is 10 GiB. The cgroup already reached a
  `memory.peak` of 10.69 GB once.
- At rest, the cgroup holds 0.1 GB of anon memory and 5.6 GB of file cache.
  The kernel can reclaim the file cache, so about 9.5 GiB is free for anon
  memory.

**The copies on the load path** (burn 0.22.1, `burn-store`):

1. `SafetensorsStore::from_file` maps the file into memory (mmap). The pages
   are file cache: they count in RSS and in the cgroup, but the kernel can
   reclaim them. At most 2.53 GiB.
2. `topology.init` makes lazy `Param`s. `Applier::map_float` reads only
   `lazy_shape()` and `lazy_device()`, so no initializer runs for a loaded
   parameter.
3. For one tensor at a time: `tensor.data().to_vec()` copies the bytes out of
   the map. `PyTorchToBurnAdapter` makes a transposed copy of a `Linear`
   weight. `FloatCastAdapter` to f32 does nothing on an F32 tensor. Then
   `Tensor::from_data` makes the parameter. These copies are transient. Each
   is at most 48 MiB, so together they are at most about 150 MiB.
4. The module parameters: 2.53 GiB of anon memory, until the end.

**Estimated peak.** The anon memory is about 2.7 GiB (2.53 GiB of parameters,
the transient copies and the process). The RSS with the mapped file pages is
at most about 5.3 GiB. The cap is 10 GiB, so the f32 load must fit.
