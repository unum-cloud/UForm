# Verification

Model checking for the mesh protocols and the arena's lifetime, each a Promela model checked with [Spin](https://spinroot.com), for reviewers weighing what the guarantees rest on.
The mesh protocols are GPU flags, RDMA writes and files rather than C++ atomics, so no GenMC client reads the code itself.

- `mesh_rendezvous.pml`: two processes wiring one phase twice over the shared exchange directory.
- `multimem_barrier.pml`: two members and two consumers sharing the one counting barrier of a multimem domain.
- `window_reuse.pml`: two members staging a multimem window, reading each other's after a domain barrier, and restaging it in the next step.
- `gdaki_doubling.pml`: two multimem domains running one recursive-doubling round over InfiniBand, step after step.
- `gateway_ordering.pml`: two hosts of a gateway and a peer each, running the trainer's step three times.
- `probe_teardown.pml`: two hosts wiring a queue pair per probe generation and destroying it before the next generation wires its own.
- `arena_lifetime.pml`: an arena's calls, generation and exports, its free and its executor's free, the same file in every engine.

## Running

`verification/check.sh` runs every `@verify` line through ForkUnion's runner, from the `forkunion` submodule or from the checkout `FORKUNION_SOURCE` names.
Run one model with `verification/check.sh window_reuse.pml`.
[ForkUnion's verification README](../forkunion/verification/README.md) documents the runner, the `@verify` grammar and the memory budgets.

## What the Models Found

Each finding names the rule a model enforces and the model that fails without it:

- Every wiring phase keys its payloads and barriers with a generation the topology hands out, or the second multimem domain of a run reads the first one's slice handles and passes its stale release: [`mesh_rendezvous.pml`](mesh_rendezvous.pml).
- The distributed contrastive loss crosses a barrier after its reduce reads its peers' windows, or a loss run twice with no optimizer step between restages a window a peer still reads; the mixer has no such barrier and relies on the optimizer's: [`window_reuse.pml`](window_reuse.pml).
- Every member crosses every consumer's barrier, in one order, since the barrier counts arrivals and has no label, and the arrival is a release reduction for the spin's acquire: [`multimem_barrier.pml`](multimem_barrier.pml).
- The InfiniBand all-reduce lands into the landing of its step's parity, while the all-gather lands into its payload with no parity and needs a later exchange before its next step, which the trainer's force and gradient all-reduces give: [`gdaki_doubling.pml`](gdaki_doubling.pml).
- Every peer reads the gateway's world mean after the optimizer's second barrier, and the mixer's barrier already orders the gateway's restage after those reads, which the first barrier alone must do in a step with no mixer and no contrasts: [`gateway_ordering.pml`](gateway_ordering.pml).
- A host destroys a probe's queue pair only after a host barrier, since its NIC may acknowledge the partner's last write after the host saw it land, and the barrier suffices because every post kernel drains its own write's completion: [`probe_teardown.pml`](probe_teardown.pml).
- An arena's free waits out the calls naming it, or a deferred call writes outputs the free deleted; with every export closed first and the executor freed after the arena, as the frees document, nothing touches either after its free: [`arena_lifetime.pml`](arena_lifetime.pml).
- A call advances its arena's generation once, after the export count and the executor's claim admitted it and never on its body's re-hold, and a binding copies an output only under an export, re-reading the generation inside it, or a copy reads the next call's outputs as current: [`arena_lifetime.pml`](arena_lifetime.pml).
- The last arena's free releases a closed executor's pool and devices under the executor's claim, as the close does, or a call on another arena that took the claim before the close drives them after their release: [`arena_lifetime.pml`](arena_lifetime.pml).
- A call takes the arena and an export raises the count each with a sequentially consistent read-modify-write before reading the other's word, or both read the other's from before and the call rewinds outputs the export holds: [`arena_lifetime.pml`](arena_lifetime.pml).
- A call the pool refuses after its claims has advanced the generation without rewinding, which reads earlier results as stale and never as current: [`arena_lifetime.pml`](arena_lifetime.pml).

## What Is Not Covered

No guarantee here reads stronger than its models, and the models leave these out:

- Each model is a hand-written abstraction of its header, so a drift between a model and the code it describes goes unnoticed until review.
- Every mesh model runs 2 members, 2 hosts or 2 domains, and wider worlds are not checked.
- `gdaki_doubling.pml`, `mesh_rendezvous.pml`, `probe_teardown.pml` and `window_reuse.pml` check sequential consistency alone, while the barrier, gateway and arena models also run under RC11.
- The InfiniBand models assume in-order Reliable-Connection delivery and the NIC behavior the transport relies on, and nothing here runs on a fabric.
- A `multimem` reduction and its release add enter the models as single atomic steps, as NVIDIA documents them, with no litmus test on hardware behind them.
- Deadlines and the traps they raise, the loaders, the mixer's routing and the numerics of the reductions are left to the conformance suites in [`test/`](../test/README.md).
