# 05: Load probe for the 2.72 GB checkpoint

Type: task

Status: open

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
