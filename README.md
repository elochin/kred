# Kohonen-RED (KRED) for ns-3.48

An out-of-tree **ns-3.48 (C++23)** module implementing **Kohonen-RED (KRED)**, an Active Queue Management (AQM) discipline that adapts RED's maximum drop probability (`max_p`) using a 2D Kohonen Self-Organizing Map (SOM).

This repository is an updated, audited, and reproducible port of the original **ns-2** implementation of KRED (Lochin & Talavera, IEEE ICC 2008 / *Engineering Applications of Artificial Intelligence*, 2011). The original ns-2 code (archived in [`doc/ns-2/`](doc/ns-2/)) was developed by **Emmanuel Lochin**, and this **ns-3.48** port was developed using **Gemini Orchestrator** (Hydrogen and Neon models).

> **Citation Request:** If you use this code in your research, simulations, or publications, please cite the reference papers listed in [Reference & How to Cite](#reference--how-to-cite) below.

---

## Key Features

- **Standalone C++23 SOM core (`kred::SomMap`):** Zero ns-3 dependency in the algorithmic core, no global mutable state, RAII `std::vector` storage, injected RNG callbacks, row-major grid indexing (`r * cols + c`), `NaN` / `sigma <= 0` numerical guards, cached neighborhood evaluation, Quantization Error (QE) and Topographic Error (TE-4 / TE-8) metrics.
- **Versioned weight serialization (`KRED_SOM_V1`):** Full-precision (`%.17g`) ASCII format with header metadata (`rows`, `cols`, `input_dim`, `output_dim`, `seed`, `run`, `legacy`, `min_th`, `max_th`, `train_steps`), strict validation, atomic loading, and backward-compatible reading of legacy flat ns-2 `net-dump.txt` files (`625 × 3` floats).
- **ns-3 Queue Discipline (`ns3::KredQueueDisc`):** Subclass of `ns3::QueueDisc` (`SINGLE_INTERNAL_QUEUE`) — no modification to ns-3 `src/` required — exposing full `TypeId` attributes, 6 `TraceSource`s, ECN marking support, gentle/hard-drop modes, `AssignStreams()` (100% ns-3 RNG, zero `rand()`/`time()`), and graceful fallback to standard RED if a weight file is missing or corrupted.
- **Dual Mode (`Legacy` vs Corrected):**
  - `Legacy = true`: reproduces the original ns-2 `kred.cc` algorithmic behavior (uncentered score `-ave²`, `[-30, 30]` initialization, output `0.0`, exploration noise `σ = 1.0`, unclamped inference and freeze outside thresholds, static `gentle` `vC`/`vD` coefficients, strict `now > lastSet + interval`) while remaining memory-safe, leak-free, UB-free, and deterministic.
  - `Legacy = false`: applies the audit fixes (target-centered score `-(ave - target)²`, `[MinTh, MaxTh]` initialization, output `1 / LInterm`, configurable `ExploreSigma`, clamped `[0.01, 1.0]` inference with `InitKred` outside thresholds, dynamic `gentle` coefficients, persistent `m_prevQLen`, optional early stopping).
- **Helper, Examples & Scripts:**
  - `ns3::KredHelper` for ergonomic installation and RNG stream assignment.
  - `kred-train` (offline training equivalent of `train.tcl`) and `kred-sim` (evaluation equivalent of `kred.tcl` / `kred-grad.tcl`, supporting `kred`, `kred-legacy`, `red`, `ared`, and `droptail` across `grad`, `step`, and `step-rttvar` scenarios).
  - Portable Python 3 campaign runner (`scripts/run_campaign.py`, resumable, parallel, optional CPU pinning via `taskset`) and statistical analysis/plotting script (`scripts/analyze_campaign.py`: 95% Student-t CI, Welch t-test, Mann-Whitney U test, `matplotlib` with `gnuplot` fallback).
- **Verified Quality:**
  - 11-case ns-3 `TestSuite` (`kred`): `SomMap` math/convergence/serialization, RED EWMA & idle time, empirical vs theoretical drop rate (`Wait = false` and `true`), `Legacy` vs corrected tests, graceful fallback, and end-to-end TCP mini-simulation.
  - 0 warnings in `contrib/kred/` under `-std=c++23 -Wall -Wextra -Wpedantic`.
  - Clean under ASan + UBSan + LSan (`debug`) and Valgrind (`0 bytes in 0 blocks`, `0 errors`).
  - `lcov` coverage on `model/` and `helper/`: **86.3% lines (866/1004)**, **85.7% functions (54/63)**.
  - Strict determinism: identical seeds and runs produce bit-for-bit identical CSV outputs.

---

## Repository Structure

```text
.
├── CMakeLists.txt
├── LICENSE                       # GNU GPL v2 (SPDX: GPL-2.0-only)
├── README.md
├── doc/
│   ├── kred.md                   # Module overview and KRED_SOM_V1 format spec
│   └── ns-2/                     # Original ns-2 source (kred.{h,cc}, train.tcl, kred.tcl)
├── model/
│   ├── som-map.h / som-map.cc    # Pure C++23 SOM engine (no ns-3 dependency)
│   └── kred-queue-disc.h / .cc   # ns3::KredQueueDisc : public ns3::QueueDisc
├── helper/
│   └── kred-helper.h / .cc       # ns3::KredHelper
├── examples/
│   ├── CMakeLists.txt
│   ├── kred-train.cc             # Offline SOM training -> KRED_SOM_V1 weight file
│   └── kred-sim.cc               # Multi-AQM benchmark simulator -> CSV summaries & traces
├── test/
│   └── kred-test-suite.cc        # 11 unit, audit, and system test cases
└── scripts/
    ├── run_campaign.py           # Parallel, resumable multi-run campaign runner
    └── analyze_campaign.py       # 95% CI, Welch/Mann-Whitney U tests, figures
```

---

## Installation (ns-3.48)

### Prerequisites

- **ns-3.48** source tree.
- C++23 compiler (tested with GCC 13.3.0 and GCC 15.2.0; minimum supported by ns-3.48: GCC ≥ 11 or Clang ≥ 17).
- CMake ≥ 3.25.
- Optional: Python 3 (`scipy` and `matplotlib` for exact p-values and publication plots; `gnuplot` is used as a fallback if `matplotlib` is absent).
- Optional: `valgrind`, `lcov`/`gcov`.

### Step 1: Clone into `contrib/kred`

Because this repository root is the ns-3 module itself, clone it directly under `ns-3.48/contrib/kred`:

```bash
cd /path/to/ns-3.48
git clone <REPO_URL> contrib/kred
```

### Step 2: Configure and Build

```bash
# Recommended optimized build (for simulation campaigns)
./ns3 configure -d optimized --enable-examples --enable-tests \
  --enable-modules="point-to-point,internet,applications,traffic-control,flow-monitor,kred" \
  --filter-module-examples-and-tests=kred

./ns3 build kred kred-test test-runner kred-train kred-sim
```

> **Note:** If you already configured ns-3 with a different `--enable-modules=...` list, append `,kred` to it so CMake enables this module. To build with all modules enabled, omit `--enable-modules` and `--filter-module-examples-and-tests`.

### Step 3: Verify with the Unit Test Suite

```bash
./test.py --no-build -s kred -v
```

Expected output: `[1/1] PASS: TestSuite kred` (all 11 test cases passing).

For a debug build with Address, Leak, and Undefined Behavior sanitizers:

```bash
./ns3 configure -d debug --enable-sanitizers --disable-gcov --enable-examples --enable-tests \
  --enable-modules="point-to-point,internet,applications,traffic-control,flow-monitor,kred" \
  --filter-module-examples-and-tests=kred
./ns3 build kred kred-test test-runner kred-train kred-sim
./test.py --no-build -s kred -v
```

---

## Usage Manual

### 1. Quick Start (Offline Training + Evaluation)

KRED operates in two phases: **offline training** (`kred-train`), followed by **frozen-weight evaluation** (`kred-sim`).

```bash
BIN=./build/contrib/kred/examples

# Step 1: Train a 25x25 SOM (20 long-lived TCP NewReno flows, 600 s simulated)
$BIN/ns3.48-kred-train-optimized \
  --legacy=false \
  --nFlows=20 \
  --duration=600 \
  --bottleneckRate=5Mbps \
  --accessRate=10Mbps \
  --delay=50ms \
  --trainSteps=40000 \
  --seed=1 --run=1 \
  --weightFile=/tmp/kred_weights.txt \
  --traceCsv=/tmp/kred_train_trace.csv

# Step 2: Evaluate on Scenario 2 (step changes: 50/25/100/50/25/100 TCP flows)
$BIN/ns3.48-kred-sim-optimized \
  --aqm=kred \
  --scenario=step \
  --delay=30ms \
  --duration=300 --warmup=50 \
  --seed=1 --run=1 \
  --weightFile=/tmp/kred_weights.txt \
  --traceCsv=/tmp/kred_step_trace.csv \
  --summaryCsv=/tmp/kred_summary.csv
```

To reproduce the original ns-2 algorithmic behavior, pass `--legacy=true` to `kred-train` and `--aqm=kred-legacy` to `kred-sim`.

### 2. `kred-train` CLI Options

| Flag | Default | Description |
|---|---:|---|
| `--legacy` | `false` | `true` for ns-2 legacy behavior, `false` for audit-corrected mode |
| `--nFlows` | `20` | Number of long-lived TCP NewReno flows |
| `--duration` | `600.0` | Simulated training duration (s) |
| `--bottleneckRate` | `5Mbps` | Core bottleneck link capacity |
| `--accessRate` | `10Mbps` | Access link capacity |
| `--delay` | `50ms` | One-way core link delay |
| `--queueSize` | `200` | Core queue limit (packets) |
| `--minTh` / `--maxTh` | `100` / `150` | RED thresholds (packets) |
| `--qW` | `0.00008` | EWMA weight |
| `--lInterm` | `10.0` | Inverse of initial `max_p` (`1 / lInterm`) |
| `--trainSteps` | `40000` | Maximum SOM training steps |
| `--somRows` / `--somCols` | `25` / `25` | Kohonen grid dimensions |
| `--exploreSigma` | `0.05` | Gaussian exploration std dev (`Legacy=false`) |
| `--earlyStopWindow` | `0` | Window size for optional early stopping (`0` disables) |
| `--earlyStopTol` | `0.02` | Max relative deviation from target for early stopping |
| `--seed` / `--run` | `1` / `1` | ns-3 RNG seed and run number |
| `--weightFile` | `kred-weights.txt` | Output `KRED_SOM_V1` weight file path |
| `--traceCsv` | `""` | Optional periodic training trace CSV |

### 3. `kred-sim` CLI Options

| Flag | Default | Description |
|---|---:|---|
| `--aqm` | `kred` | Queue discipline: `kred`, `kred-legacy`, `red`, `ared`, `droptail` |
| `--scenario` | `step` | Traffic scenario: `grad` (50→250 ramp), `step` (50/25/100/50/25/100), `step-rttvar` |
| `--delay` | `30ms` | One-way core link delay |
| `--bottleneckRate` | `5Mbps` | Core bottleneck link capacity |
| `--accessRate` | `10Mbps` | Access link capacity |
| `--queueSize` | `200` | Core queue limit (packets) |
| `--minTh` | `-1` (auto) | Min threshold (`100` for KRED, `50` for RED/ARED) |
| `--maxTh` | `150` | Max threshold (packets) |
| `--qW` | `0.00008` | EWMA weight |
| `--lInterm` | `10.0` | Inverse of initial `max_p` |
| `--weightFile` | `""` | Path to `KRED_SOM_V1` (or legacy `625 × 3` dump) for `kred`/`kred-legacy` |
| `--somRows` / `--somCols` | `25` / `25` | Kohonen grid dimensions |
| `--duration` / `--warmup` | `300.0` / `50.0` | Total duration and excluded warmup period (s) |
| `--sampleInterval` | `0.1` | Queue sampling interval (s) |
| `--seed` / `--run` | `1` / `1` | ns-3 RNG seed and run number |
| `--traceCsv` | `""` | Optional time-series CSV (`time_s,cur_q_pkts,avg_q_pkts,cur_max_p`) |
| `--summaryCsv` | `""` | Optional summary CSV (appends one row per run) |

### 4. Programmatic C++ Usage

When installing `KredQueueDisc` on a `PointToPointNetDevice`, set the device's internal queue to `1p` so buffering and AQM decisions take place inside `KredQueueDisc`:

```cpp
#include "ns3/kred-helper.h"
#include "ns3/kred-queue-disc.h"

PointToPointHelper coreP2p;
coreP2p.SetDeviceAttribute("DataRate", StringValue("5Mbps"));
coreP2p.SetChannelAttribute("Delay", StringValue("30ms"));
coreP2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", QueueSizeValue(QueueSize("1p")));
NetDeviceContainer coreDevs = coreP2p.Install(coreNodes);

KredHelper kred;
kred.SetAttribute("MaxSize", QueueSizeValue(QueueSize("200p")));
kred.SetAttribute("MinTh", DoubleValue(100.0));
kred.SetAttribute("MaxTh", DoubleValue(150.0));
kred.SetAttribute("QW", DoubleValue(0.00008));
kred.SetAttribute("Legacy", BooleanValue(false));
kred.SetAttribute("TrainSteps", IntegerValue(-1)); // -1: inference, >0: train, 0: plain RED
kred.SetAttribute("WeightFile", StringValue("/path/to/kred_weights.txt"));

QueueDiscContainer qds = kred.Install(coreDevs.Get(0));
KredHelper::AssignStreams(qds, 100); // consumes 2 RNG streams per KredQueueDisc
```

### 5. Key Attributes & TraceSources (`ns3::KredQueueDisc`)

**Attributes:** `MeanPktSize`, `IdlePktSize`, `Wait`, `Gentle`, `MinTh`, `MaxTh`, `MaxSize`, `QW`, `LInterm`, `Ns1Compat`, `LinkBandwidth`, `LinkDelay`, `UseEcn`, `UseHardDrop`, `Legacy`, `SomRows`, `SomCols`, `TrainSteps`, `Interval`, `CurQLenMethod`, `WeightFile`, `SaveWeightFile`, `ExploreSigma`, `TargetQueue`, `EarlyStopWindow`, `EarlyStopTolerance`.

**TraceSources:** `CurrentQueueLength` (`uint32_t`), `AverageQueueLength` (`double`), `DropProbability` (`double`), `CurMaxP` (`double`), `SomWinner` (`uint32_t`), `DropReason` (`std::string`).

### 6. Running Multi-Seed Campaigns & Analysis

```bash
# Dry run to inspect the full 586-job schedule
python3 scripts/run_campaign.py --ns3-dir /path/to/ns-3.48 --out-dir ./kred-results --runs 10 --dry-run

# Execute in parallel (resumable; add --pin-physical-cores on 40C/80T hosts)
python3 scripts/run_campaign.py --ns3-dir /path/to/ns-3.48 --out-dir ./kred-results --jobs 16 --runs 10

# Compute 95% confidence intervals, Welch & Mann-Whitney U tests, and figures
python3 scripts/analyze_campaign.py --out-dir ./kred-results
```

Outputs are written to `./kred-results/results/` (`campaign_summary.csv`, `summary_stats.csv`, `statistical_tests.md`, `journal.jsonl`) and `./kred-results/figures/`.

---

## Reference & How to Cite

If you use this software in academic research, benchmarks, or derivative publications, **please cite the reference paper below**:

- **Reference IEEE paper:**  
  E. Lochin and B. Talavera, *"Managing network congestion with a Kohonen-based RED queue"*, in *Proceedings of the IEEE International Conference on Communications (ICC 2008)*, Beijing, China, May 2008.  
  URL: https://ieeexplore.ieee.org/document/4534083 — DOI: `10.1109/ICC.2008.1047`

```bibtex
@inproceedings{lochin2008kred,
  author    = {Lochin, Emmanuel and Talavera, Bruno},
  title     = {Managing network congestion with a Kohonen-based {RED} queue},
  booktitle = {Proceedings of the {IEEE} International Conference on Communications ({ICC} 2008)},
  year      = {2008},
  month     = may,
  address   = {Beijing, China},
  doi       = {10.1109/ICC.2008.1047},
  url       = {https://ieeexplore.ieee.org/document/4534083}
}
```

- **Extended journal version:**  
  E. Lochin and B. Talavera, *"Managing Internet routers congested links with a Kohonen-RED queue"*, *Engineering Applications of Artificial Intelligence*, vol. 24, no. 1, pp. 77–86, 2011.  
  DOI: `10.1016/j.engappai.2010.10.012`

```bibtex
@article{lochin2011kred,
  author  = {Lochin, Emmanuel and Talavera, Bruno},
  title   = {Managing {Internet} routers congested links with a {Kohonen-RED} queue},
  journal = {Engineering Applications of Artificial Intelligence},
  volume  = {24},
  number  = {1},
  pages   = {77--86},
  year    = {2011},
  doi     = {10.1016/j.engappai.2010.10.012}
}
```

---

## License & Acknowledgments

This module is released under the **GNU General Public License v2.0 (`GPL-2.0-only`)** — see [LICENSE](LICENSE) — consistent with ns-3.

- Original KRED concept: **Emmanuel Lochin** and **Bruno Talavera**.
- Original ns-2 implementation (`doc/ns-2/`): developed by **Emmanuel Lochin**.
- ns-3.48 port: developed using **Gemini Orchestrator** (Hydrogen and Neon models).
- Original pole-balancing SOM implementation adapted by KRED: **Karsten Kutza** (1996), based on **Teuvo Kohonen**, *"Self-Organized Formation of Topologically Correct Feature Maps"*, *Biological Cybernetics*, 43:59–69, 1982.
- RED algorithm: **Sally Floyd** and **Van Jacobson**, *"Random Early Detection Gateways for Congestion Avoidance"*, *IEEE/ACM Transactions on Networking*, 1(4):397–413, 1993.
