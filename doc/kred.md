# `contrib/kred` Module (ns-3.48)

Out-of-tree **ns-3.48** port of **Kohonen-RED (KRED)** from the original ns-2 implementation archived in `doc/ns-2/` (`kred.h`, `kred.cc`, `train.tcl`, `kred.tcl`). The original ns-2 code was developed by **Emmanuel Lochin**, and this ns-3.48 port was developed using **Gemini Orchestrator** (Hydrogen and Neon models). It supports two modes:

- `Legacy = true`: faithfully reproduces the original ns-2 algorithmic behavior (including its audited flaws) while remaining memory-safe, leak-free, UB-free, and reproducible via ns-3 RNG streams.
- `Legacy = false`: applies the audited algorithmic and numerical fixes.

## Classes

- **`kred::SomMap`** (`model/som-map.{h,cc}`): Standalone pure C++23 Self-Organizing Map (SOM) engine with no ns-3 dependency and no global mutable state, injected RNG callbacks, row-major indexing (`r * cols + c`), `NaN` and `sigma <= 0` guards, Quantization Error (QE) and Topographic Error (TE) metrics, and versioned `KRED_SOM_V1` serialization (plus backward-compatible loading of legacy flat `625 x 3` `net-dump.txt` files).
- **`ns3::KredQueueDisc`** (`model/kred-queue-disc.{h,cc}`): Subclass of `ns3::QueueDisc` (`SINGLE_INTERNAL_QUEUE`), because `ns3::RedQueueDisc` in ns-3.48 exposes no `protected` hooks and `src/` is kept unmodified.
- **`ns3::KredHelper`** (`helper/kred-helper.{h,cc}`): Helper for installing `KredQueueDisc` on `NetDevice` instances and assigning deterministic RNG streams.

## Summary of `Legacy = true` vs. `Legacy = false`

| Area | `Legacy = true` (ns-2 behavior) | `Legacy = false` (corrected) |
|---|---|---|
| Reinforcement score (`A-01`) | `-ave^2` (pulls toward `0` / `MinTh`) | `-(ave - target)^2` (default target: `0.5 * (MinTh + MaxTh)`) |
| Instantaneous history (`A-02`) | `kqlenOld = 0.0` (non-persistent, UB-free) | Persistent `m_prevQLen` member |
| Weight initialization (`A-08`) | Input `[-30, 30]`, output `0.0` | Input `[MinTh, MaxTh]`, output `1 / LInterm` |
| Exploration noise (`A-09`) | Gaussian std dev `1.0` | Configurable `ExploreSigma` (default `0.05`) |
| Inference bounds & out-of-band (`A-11`) | Raw `Output[0]`; frozen outside `(MinTh, MaxTh)` | Clamped to `[0.01, 1.0]`; `InitKred` adapts outside thresholds |
| `Gentle` slope coefficients (`A-12`) | Frozen at initialization | Recomputed whenever `CurMaxP` changes |
| Update time gate (`A-16`) | Strict `now > lastSet + interval` | `now >= lastSet + interval` + optional early stopping |

Memory safety (`std::vector` RAII, `A-05`), rectangular indexing (`r * cols + c`, `A-03`), graceful file-load fallback without `abort()` (`A-04`), ns-3 RNG streams (`A-06`/`A-07`), per-instance state (`A-10`), `NaN`/`sigma <= 0` guards (`A-13`/`A-14`), eager loading in `InitializeParams()` (`A-15`), and strict `TrainCount <= TrainSteps` bounds (`A-17`) are enforced in both modes.

## `KRED_SOM_V1` Weight File Format

```text
KRED_SOM_V1
rows 25
cols 25
input_dim 2
output_dim 1
seed 1
run 1
legacy 0
min_th 100
max_th 150
train_steps 40000
data
<w_in_0> <w_in_1> <w_out_0> <step_size> <d_score_mean>
... (rows * cols lines formatted with %.17g precision)
```

## Conceptual Mapping: ns-2 to ns-3.48

| ns-2 | ns-3.48 |
|---|---|
| `Queue/RED/KRED` | `ns3::KredQueueDisc` |
| `Queue/RED` (RED / ARED) | `ns3::RedQueueDisc` (`ARED=true` / `AdaptMaxP=true`) |
| `Queue/DropTail` | `ns3::FifoQueueDisc` |
| `train.tcl` | `examples/kred-train.cc` |
| `kred.tcl` / `kred-grad.tcl` | `examples/kred-sim.cc` |
| `TCP/Newreno` + `FTP` | `ns3::TcpNewReno` + `ns3::BulkSendApplication` + `PacketSink` |
| `srand(4715)` / ns-2 RNG | `RngSeedManager::SetSeed` / `SetRun` + `AssignStreams()` |
| `stats-queue.tr` / `out.tr` | `TraceSource` callbacks + `PacketSink` / CSV output |
