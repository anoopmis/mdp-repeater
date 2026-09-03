# MDP-Based Quantum Repeater Swap Scheduling

This repository contains the simulation and implementation of an **MDP-based intra-repeater swap scheduling framework** for quantum repeaters with limited quantum memory and multiple Bell State Measurement (BSM) units.

The code models the scheduling of entanglement-swapping operations at a quantum repeater where stored EPR pairs have different fidelities and may degrade over time. The objective is to determine which EPR pairs should be selected for swapping while accounting for fidelity requirements, limited memory, and the number of available BSM units.

The repository contains both the **MDP-based scheduling approach** and several heuristic policies used as baselines.

## Problem Overview

A quantum repeater stores halves of EPR pairs in its quantum memory. Each stored EPR pair is associated with an end node requesting entanglement. When two compatible EPR halves are available, the repeater can perform a Bell State Measurement (BSM) on them to establish entanglement between the corresponding end nodes.

The repeater has:

* Limited quantum-memory capacity.
* A limited number of BSM units.
* EPR pairs with different fidelities.
* Fidelity degradation due to decoherence.
* A minimum fidelity requirement for performing a swap.
* A stochastic arrival process for new EPR pairs.

Consequently, the repeater must decide **which eligible EPR pairs should be consumed by the available BSM units at each time step**.

This repository implements this scheduling problem as a Markov Decision Process (MDP) and evaluates the resulting policy against heuristic approaches.

## MDP Formulation

The original MDP represents the repeater state using the fidelities of the individual memory slots:

```text
(f1, f2, ..., fm)
```

where `m` is the number of memory slots and each `fi` represents the fidelity of the EPR pair stored in slot `i`.

To reduce the state space, the repository also implements an **aggregate-state MDP**. Instead of explicitly representing every memory slot, the aggregate state records the number of EPR pairs in each fidelity category for the two endpoint sides:

```text
(hA, hB)
```

where each element represents the number of stored EPR pairs belonging to a particular fidelity bin.

For example, the fidelity categories used in the experiments are:

```text
[0.75, 0.80, 0.85, 0.90, 1.00]
```

The aggregate formulation substantially reduces the state representation while retaining the information required by the scheduling policy.

## Scheduling Objective

The MDP determines whether the repeater should:

* Perform one or more entanglement swaps.
* Discard an unusable EPR pair.
* Wait for additional EPR pairs.

A swap consumes two compatible EPR memory entries. When multiple BSM units are available, multiple disjoint EPR pairs can be selected and processed concurrently, with one BSM unit assigned to each selected pair.

The BSM units are identical, so the scheduling policy determines the selected EPR pairs rather than assigning a priority among BSM units.

## Policies

The simulation framework compares the MDP policy with several scheduling policies:

### Aggregate MDP

The aggregate MDP policy is obtained using value iteration over the aggregate fidelity-count state space. During simulation, the aggregate state is used to select the corresponding scheduling action.

### Greedy

The Greedy policy selects eligible EPR pairs with the highest minimum fidelity.

### FIFO

The FIFO policy selects eligible pairs according to their memory-order/availability order.

### OFV

The OFV policy is implemented as a fidelity-based proxy for selecting older or lower-fidelity eligible EPR pairs.

### Max-Min

The Max-Min policy prioritizes eligible pairs according to their minimum fidelity.

### Myopic

A myopic policy is also included in the codebase for comparison with policies that optimize only the immediate decision.

## Simulation Model

The simulation uses discrete time steps.

At each simulation step:

1. The scheduling policy observes the current repeater state.
2. Eligible EPR pairs are selected for swapping.
3. Selected pairs are consumed if their fidelity satisfies the threshold.
4. The fidelity of the remaining stored EPR pairs decays.
5. Stored pairs may be lost probabilistically.
6. Empty memory slots may receive newly generated EPR pairs.

The current experimental implementation uses parameters such as:

| Parameter                 | Default |
| ------------------------- | ------: |
| Number of BSM units (`n`) |       2 |
| Memory slots (`m`)        |       6 |
| Simulation steps          |    5000 |
| Repetitions               |     100 |
| Fidelity threshold        |    0.80 |
| Initial fidelity          |    0.85 |
| Arrival probability (`λ`) |    0.20 |
| Mean fidelity decay       |    0.95 |
| Fidelity-decay variation  |    0.02 |

These parameters can be modified through the command-line interface of the simulation script.

## Repository Contents

| File                                       | Description                                                                        |
| ------------------------------------------ | ---------------------------------------------------------------------------------- |
| `EXP_AGGREGATE_MDP_OFV_TEST_V6.py`         | Main simulation and evaluation script for the aggregate MDP and heuristic policies |
| `val_iter_aggregate_exact_V3_optimized.py` | Optimized value-iteration implementation for the aggregate-state MDP               |
| `val_iter_new.py`                          | Earlier implementation of the MDP/value-iteration approach                         |
| `val_iter.py`                              | Earlier value-iteration implementation                                             |
| `exp - new.py`                             | Experimental simulation implementation                                             |
| `exp-new2.py`                              | Experimental simulation implementation                                             |
| `*.pkl`                                    | Saved MDP policies generated by value iteration                                    |
| `throughput_results_*.csv`                 | Simulation throughput results                                                      |
| `throughput_plot_*.png`                    | Generated throughput plots                                                         |

## Requirements

The implementation is written in Python 3.

The main simulation uses the following Python packages:

```text
matplotlib
```

The remaining modules used by the implementation are part of the Python standard library.

Install Matplotlib using:

```bash
pip install matplotlib
```

A virtual environment is recommended:

```bash
python -m venv venv
```

Activate it using:

### Linux/macOS

```bash
source venv/bin/activate
```

### Windows

```powershell
venv\Scripts\activate
```

Then install the required package:

```bash
pip install matplotlib
```

## Running the Value Iteration

The aggregate MDP policy is generated using:

```bash
python val_iter_aggregate_exact_V3_optimized.py
```

The value-iteration implementation generates a policy for a specified combination of:

* Number of BSM units.
* Quantum-memory size.
* EPR arrival probability.

The resulting policy is stored as a Python pickle file and can subsequently be used by the simulation.

## Running the Simulation

The main evaluation script is:

```bash
python EXP_AGGREGATE_MDP_OFV_TEST_V6.py
```

The simulation accepts the following parameters:

```text
--n    Number of BSM/swap units
--m    Number of memory slots
--l    EPR arrival probability
```

For example:

```bash
python EXP_AGGREGATE_MDP_OFV_TEST_V6.py --n 2 --m 6 --l 0.2
```

For a higher EPR arrival probability:

```bash
python EXP_AGGREGATE_MDP_OFV_TEST_V6.py --n 2 --m 6 --l 0.9
```

The simulation evaluates each policy over multiple independent runs and reports the average throughput and execution time.

## Throughput

Throughput is measured as the average number of successful entanglement swaps per simulation time step:

```text
Throughput =
    Total successful swaps / Number of simulation steps
```

Since multiple BSM units may operate concurrently, the throughput can exceed one successful swap per simulation step when more than one BSM unit is available.

For example, with `n = 2`, up to two successful swaps can be performed during a single simulation step.

## Experimental Evaluation

The repository includes experiments for different combinations of:

* Number of BSM units.
* Quantum-memory capacity.
* EPR arrival probability.
* Scheduling policies.

Example configurations included in the repository are:

```text
(n, m) = (1, 2)
(n, m) = (1, 6)
(n, m) = (2, 4)
(n, m) = (2, 6)
(n, m) = (3, 6)
```

The repository also contains saved policies and corresponding throughput results for multiple arrival probabilities.

## Reproducibility

The experiments can be reproduced by first generating the required MDP policy for the desired `(n, m, λ)` configuration and then running the corresponding simulation.

For example:

```bash
python val_iter_aggregate_exact_V3_optimized.py
python EXP_AGGREGATE_MDP_OFV_TEST_V6.py --n 2 --m 6 --l 0.2
```

The simulation performs 100 independent repetitions, with each repetition consisting of 5000 discrete simulation steps.

The generated results include:

* Average throughput.
* Per-run throughput.
* Policy execution time.
* CSV result files.
* Throughput plots.

## Saved Policies and Results

The repository contains pre-generated policy files in `.pkl` format as well as throughput results in `.csv` format. These files correspond to different combinations of memory capacity, BSM capacity, and EPR arrival probability.

This allows experiments to be reproduced without necessarily regenerating every policy.

## Conceptual Model

The implementation follows the following high-level model:

```text
                 EPR Generation
                       |
                       v
              +------------------+
              |  Quantum Memory  |
              |                  |
              | f1  f2 ... fm    |
              +--------+---------+
                       |
                       v
              +------------------+
              | Swap Scheduler   |
              +--------+---------+
                       |
              +--------+---------+
              |                  |
          BSM Unit 1          BSM Unit n
              |                  |
              +--------+---------+
                       |
                       v
              Successful Swaps
```

The scheduler operates between EPR generation/storage and the available BSM resources.

## Research Context

This repository accompanies research on resource-aware scheduling in quantum repeater networks. The implementation is intended to study the effect of limited quantum memory, finite BSM capacity, EPR arrival rates, and fidelity degradation on repeater throughput.

The aggregate-state MDP is particularly intended to investigate whether the scheduling problem can be solved using a compact state representation while retaining effective scheduling performance.

## Citation

If you use this implementation or the associated results in academic work, please cite the corresponding research publication.

A BibTeX entry can be added here once the final publication details are available:

```bibtex
@article{author2026quantum,
  title   = {<Paper Title>},
  author  = {<Authors>},
  journal = {<Journal/Conference>},
  year    = {2026}
}
```

## License

Please refer to the repository license for the applicable terms of use.

## Contact

For questions regarding the implementation or research, please open an issue in this repository or contact the repository author.
