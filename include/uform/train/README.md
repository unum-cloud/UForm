# Training Headers

The training engine: the trainable tower, the objectives that shape it, Adafactor, and the trainer stepping one run across the GPU mesh.
It adds gradients, losses and an optimizer to the towers of [`encoder/`](../encoder/README.md), and builds with CUDA alone.

## Files

Each header holds one part of a training run:

- `encoder_tower.hpp`: the trainable tower, from each modality's entry through the blocks to the attention pool and projection head.
- `transformer_block.cuh`: the pre-norm block, trained in BFloat16, and its forward-only E4M3 twin.
- `multimodal_masking.hpp`: the masked-modeling objective and its byte, pixel and sample reconstruction heads.
- `contrastive_relations.cuh`: the attract, repel and ignore edges both contrastive losses read per pair.
- `contrastive_segments.cuh`: the sharded sigmoid loss over pooled embeddings, the Embedder objective.
- `contrastive_tokens.cuh`: the late-interaction loss over per-byte vectors, the Reranker objective.
- `pooled_spectrum.cuh`: the coding-rate and Lipschitz regularizers of the pooled embeddings, and the gradient spike gate.
- `optimizer.hpp`: Adafactor with factored second moments, and its distributed sibling.
- `base.cuh`: one run's configuration, the five tiers, and one model replica per GPU.
- `datasets.hpp`: the weighted datasets a mixture JSON names, and the batch source loading them.
- `introspect.cuh`: the run's one telemetry ledger.
- `trainer.hpp`: the mesh every trainer of a process shares, and the trainer stepping one run.

## Comparing Tiers

Set a latency budget for each target device and workload, then compare retrieval quality among the tiers that meet it.
Hold the input resolution, frame sampling, batch size, precision and output representation fixed within each comparison.
Report recall at a fixed rank alongside median and p95 latency, throughput and peak working set.
For video, measure decoding, encoding and end-to-end latency separately.

- __CPUs and embedded devices__ need small models whose active weights and intermediate tensors fit the target cache or SRAM budget.
  Measure cache misses and memory traffic at the intended concurrency.
- __Datacenter GPUs__ can run wider layers in the same time when a narrow layer leaves Tensor Cores idle.
  Compare widths at fixed depth, measure Tensor Core utilization and keep the most accurate model that meets the latency budget.

## Spectral Regularization

The attention pool distills the per-byte encoder output into one embedding, and every retrieval query, image-text match and similarity score runs through that one vector.
Its information density and the decorrelation of its dimensions set retrieval quality, and neither follows from masked-modeling cross-entropy alone: under pure reconstruction pressure the pool collapses rank, concentrating its energy in a handful of directions.
Two opt-in regularizers shape the spectrum of the pooled code from both ends, both zero by default:

```bash
uform_base --tier tiny --mixture scripts/mixtures/text_contrastive.json --tcr-lambda 0.01 --lipschitz-lambda 0.001
```

__Total Coding Rate__, from the [MCR²](https://arxiv.org/abs/2006.08558) work, raises the floor.
With $Z$ the L2-normalized pooled rows of a batch of $N$ rows and $D$ dimensions, it maximizes

$$
R(Z) = \tfrac{1}{2} \log\det\!\left(I_D + \tfrac{D}{N \varepsilon^2}\, Z^\top Z\right)
$$

Maximizing $R(Z)$ sums the log-eigenvalues of the Gram, so the gradient pushes energy into every under-used direction, a soft and scale-controlled maximization of the effective rank.
It costs one hyperparameter, `--tcr-epsilon-squared` for $\varepsilon^2$, and it sees only the pooled tensor, so the same kernel serves every modality.
The Gram sums over every GPU of the world before a fixed-order Cholesky factors it, so every rank derives the identical rate, and aggregating over the whole batch rather than local slices sharpens cross-lingual retrieval at essentially no cost to the masked objective.

A __Lipschitz__ penalty lowers the ceiling, bounding the largest singular value of the same rows, estimated by a few steps of power iteration:

$$
L_\text{Lip} = \lambda\,\sigma_\max^2(Z) = \lambda\,\lambda_\max\!\left(Z^\top Z\right), \qquad \lambda \approx 0.001
$$

Where the coding rate lifts the whole spectrum, the Lipschitz term pulls down its top, so no single high-gain axis dominates.
The spectral norm of a rank-local Gram is itself rank-local, so this term needs no collective.
Together the two roughly quadruple the active subspace of the pooled embedding at the Tiny tier, and the gain reaches downstream retrieval.

## Matryoshka Embeddings

Since the __[Matryoshka](https://arxiv.org/abs/2205.13147)__ paper, embeddings are trained to be truncatable: the leading dimensions already form a usable vector, and each later block only sharpens it.
An index then compares only the first 64 dimensions in the coarse phases of a traversal, widening to 128, 256, 512 and 1,024 as a query closes in, so precision is spent only where it changes the ranking.
Every tier trains the nested prefixes of 64, 128, 256, 512 and 1,024 that fit its width, plus the full width, under a __[SigLIP](https://arxiv.org/abs/2303.15343)__ sigmoid loss rather than the InfoNCE of the original work.

The architecture is plain, and the difficulty is all in the implementation, since a contrastive objective lives at the scale of one batch.
With $s_{pj}$ the cosine between anchor $p$ and candidate $j$ in a batch of $N$ pairs, $t$ a temperature and $b$ a bias, CLIP-style InfoNCE normalizes each anchor over the whole batch:

$$
L_\text{InfoNCE} = -\log \frac{\exp(t \cdot s_{pp})}{\sum_{j} \exp(t \cdot s_{pj})}
$$

Every other column competes in one shared denominator, and when the similarities coincide the loss pins to $\log N$, the collapse a model falls into on a small batch.
SigLIP scores each cell of the $[N, N]$ matrix as an independent sigmoid classification instead:

$$
L_\text{SigLIP} = -\log \sigma(t \cdot s_{pp} + b) - \sum_{j \neq p} \log\!\left(1 - \sigma(t \cdot s_{pj} + b)\right)
$$

With no cross-column normalization, an unlabeled positive among the negatives costs one bounded term instead of stealing mass from the true pair.
The more rows fit, the more negatives each pair is scored against, so batch size is the objective's resolution.

So UForm computes one SigLIP loss across every GPU of the mesh, as a sum over independent pairs that partitions into one subgraph per GPU.
Each GPU scores its own embeddings against its peers' over NVLink and against landed copies of remote domains' over InfiniBand, and the forces reduce back through the collectives of [`utilities/`](../utilities/README.md#nvlink-collectives).
Each rank contributes up to 1,024 anchor-positive pairs, so a 72-GPU NVL72 domain forms a global batch of up to 73,728 Small embeddings, about 2.25× the 32,768 OpenAI used for the original CLIP.
As the batch grows into the tens of thousands, false negatives become statistically unavoidable, and the independence of every cell keeps the signal sharp at that scale.

Two loader-side properties keep the step cheap.
Text towers pack many short documents into one 4,096-byte row and pool one embedding per segment, so a large batch of short inputs never balloons the sequence budget.
Each entry can hold several positives and explicit hard negatives, which the loss gathers as extra columns, converging faster than one positive with in-batch negatives alone.

## Late Interaction

A reranker shares almost everything with the embedder, the sigmoid objective and the loss sharded across the mesh, but scores documents differently.
It reads the full encoder output, one vector per byte refined through a projection head, and scores a query against a candidate with a [ColBERT](https://arxiv.org/abs/2004.12832)-style MaxSim.
With $q_t$ a query byte past its prefix and $d_s$ a candidate byte, both unit vectors, each query byte keeps its single best match:

$$
\operatorname{MaxSim}(q, d) = \frac{1}{|q|} \sum_{t} \max_{s} \langle q_t, d_s \rangle
$$

This is the score a MaxSim index computes at serving, and each query byte's gradient flows through its best match alone.
The scores fill the same $[N, N]$ band the embedder builds, and by default each row is scored by the ranked sigmoid of every positive over every negative, where the bias cancels, so a query's own score scale never shifts its threshold.
`--pair-loss` picks between `balanced`, `ranked` and SigLIP's `sigmoid`, and `derived` keeps sigmoid for pooled embeddings and ranked for per-byte vectors.
The encoder weights are shared with the masked-modeling head, so a reranker warm-starts from the Base model and fine-tunes with hard negatives gated in per example.

The cost is storage.
A 4,000-byte passage becomes 4,000 vectors, about 1 MB in BFloat16 at the Tiny tier's 128-wide head, half that in Float8.
A production index quantizes them into centroids plus residual codes, as PLAID compresses ColBERT, a serving-layer decision the checkpoint leaves open.

## Adafactor

UForm trains with a custom CUDA [Adafactor](https://arxiv.org/abs/1804.04235), keeping a factored second moment, one row and one column vector per matrix instead of a full variance:

$$
v_{ij} = \frac{r_i\, c_j}{\operatorname{mean}(r)}, \qquad u = \frac{G}{\sqrt{v}}, \qquad u \leftarrow \frac{u}{\max\!\left(1, \operatorname{rms}(u)/d\right)}, \qquad W \leftarrow W - \eta\, u
$$

A bias-corrected first moment of the clipped update, at $\beta_1 = 0.9$ by default, lets a step follow the last few batches rather than one.
The second moment decays by $\min(\beta_2, 1 - t^{-0.8})$ at step $t$, the paper's schedule, for the weights and the learnable temperatures alike.
Every reduction is a fixed-order tree, so the update is bit-reproducible, and every replica takes the identical step from the identical world-mean gradient.

Neither [Lion](https://arxiv.org/abs/2302.06675) nor [AdamW](https://arxiv.org/abs/1711.05101) ships; both served as ablation baselines.
Lion's sign-only update steps every parameter by the same amount and discards magnitude, which on a unit-RMSNorm encoder lets the variance-destroying direction cost no more than an informative one.
In a controlled ablation Lion drove the pooled embedding to an effective rank of about 1 and a cosine of about 0.99 across two seeds, stalling at the unigram floor, while AdamW on identical data and initialization converged; a lockstep from identical weights ruled out a kernel bug.
AdamW recovers magnitude but keeps two moments per parameter and adds $\beta_2$ and $\varepsilon$ to tune per modality and schedule.
Adafactor is the middle ground: magnitude-aware at about half the state, under one learning rate from the byte embedding to the norm scales.
In a sweep over optimizers and regularizers it matched AdamW's validation loss and gave the lowest off-diagonal activation covariance of any variant, trailing AdamW only slightly on bitext retrieval.
[ByT5](https://arxiv.org/abs/2105.13626) showed Adafactor trains stably at byte-level sequence lengths and [PaLM](https://arxiv.org/abs/2204.02311) that it scales, while the 258-entry byte vocabulary keeps its usual memory win minor here.

## Why Not VICReg?

Both VICReg and DimNorm attack the symptom, rank collapse, rather than the information density of the pooled embedding, and both were superseded.
DimNorm normalized per-dimension statistics on every forward pass to hold the code off the rank-1 attractor, a role the coding rate and a fresh-encoder warm-start now play at the loss.
[VICReg](https://arxiv.org/abs/2105.04906) was dropped for a sharper reason: its variance and covariance terms act on mean-centered statistics, so they are blind to the shared-mean anisotropy the multi-prefix contrastive objective induces.
In ablation, adding it left the raw cosine at 0.9999 and retrieval at chance.
The coding rate and the Lipschitz bound shape the raw second moment $Z^\top Z$ directly, and only VICReg's covariance kernels survive, as the effective-rank metric.

## Why Attention Pooling?

Mean pooling is the uniform-attention special case of an attention pool, so attention pooling is strictly more expressive at no extra asymptotic cost.
The pool query is one learned vector of the encoder's width, broadcast across the batch as a sequence of length one, while the per-byte outputs serve as keys and values.
NumKong's ragged attention makes it as cheap as the mean, so there is one pool path and no toggle.

## Limits

The layer refuses these cases by design:

- Training runs on NVIDIA GPUs alone, in a library built with `UFORM_BUILD_TRAIN`, and refuses everywhere else.
- The forward and backward regions of a step replay as captured CUDA graphs, while the preamble, the collectives and the optimizer run eagerly; `--eager` runs every region eagerly for debugging.
- Capacities are latched at construction: whatever a batch cannot fit drops whole and is counted, never split.
