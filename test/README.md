# Conformance Suites

Plain `int main` binaries that check the library against Float64 oracles, byte-for-byte determinism, and, for the distributed parts, a real multi-node rendezvous.
Each file builds one `uform_test_<name>` binary and targets one part of the library, sharing `harness.hpp`, whose one mutable global, `test_run`, is the run in progress.
How to run, filter and write them, and the variables they read, are in [CONTRIBUTING.md](../CONTRIBUTING.md#test-suites).

## Tiers

Every distributed test has the same 3 tiers, gated by what the hardware offers:

- __Single process:__ host logic and single-GPU conformance, which always runs.
- __One process, many GPUs:__ a whole box, which runs when the GPUs are visible.
- __Many nodes:__ the `scripts/slurm/test_*.sbatch` runners, documented in [`scripts/slurm/README.md`](../scripts/slurm/README.md), the genuine happy path.

The binding suites live in `test/python/` and beside each binding, and [`test/python/readme.py`](python/readme.py) runs the Python the READMEs show.
