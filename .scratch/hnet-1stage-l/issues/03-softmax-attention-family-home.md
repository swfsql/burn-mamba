# 03: Where the softmax attention family lives

Type: grilling

Status: open

Blocked by: 02

Map: `../map.md`

## Question

Which crate holds the softmax attention family? Which crate holds the shim
around Burn, if there is one?

- The family can start in burn-mamba. A new family crate is another option.
  burn-stack stays block-agnostic (burn-stack ADR-0002).
- A small shim around a Burn part can go in burn-stack.
- The answer must let a later layer stack mix softmax attention layers with
  Mamba layers. It must not make the two families compete as arms of one enum.
