# GPU-less engine test bench

Runs the real engine code (all `.cu` files, host half only) on a fake HIP runtime. Copies and memsets are real, kernels
are recorded but not executed, graphs can be captured and replayed. That is enough to answer three kinds of questions
without a GPU: how many kernels, copies and waits a step costs, which of them really depend on each other, and whether
the bookkeeping around KV rows, snapshots and tiers stays consistent.

    CXX_HIP=/opt/rocm/bin/amdclang++ ./build.sh     # host half of about 60 files
    ./run.sh                                        # the Native-Linux pack checks

| File | Purpose |
| --- | --- |
| `fakehip.cpp`, `fakehip.h` | the runtime: sparse memory, launch log, graph capture and replay, hooks for watched kernels |
| `mkmodel.py` | sparse checkpoint with the real Core-v7 geometry and few experts per layer |
| `mkadapters.py` | a V4 nested adapter and LoRA slots with the 152 targets of Core v7++ |
| `census.cpp` | kernel, copy and wait counts per phase, plus dumps with every buffer a kernel reads or writes |
| `coherence.cpp` | random conversations; every KV row and every recurrent state must match the token history |
| `graph_dag.py` | barriers a graph needs in today's order and with reordering |
| `replay_dag.cpp` | the captured graph as input of `compile_aql_template()`: barriers and fences the AQL replay would send |
| `racecheck.py` | independent check of graphs captured with `NEFON_GRAPH_ANY_ORDER=1`, `NEFON_GRAPH_LEVEL_ORDER=1` or `NEFON_GRAPH_TAIL_FUSION=1`: buffers, order, counter banks, residual updates |
| `ordercheck.py` | independent check of a sorted graph against the first capture: every kernel runs once, every dependent pair keeps its order, and LoRA stage 2 does not touch bytes that its projection still needs. The only check for `NEFON_GRAPH_LORA_TAIL=1` |
| `vramuse.py` | arena regions used only in prefill, only in decode, or in both |

Limits: no kernel is executed, so numerics, timing and real GPU races are out of reach. A pointer argument counts as
read-only if the kernel declares it `const`, otherwise as written. Data that kernels exchange through `__device__` variables
does not show up in the arguments: `tests/test_graph_any_order_cpu.cpp` searches the sources for it, and the dump lists the
counter bank of every projection kernel.

The conversation test does not cover the V4 loop: its model of the recurrent state knows one pass per layer. For V4 only the order check (`ordercheck.py`) counts.
