# UForm Tools

Three binaries train, check and grow UForm checkpoints, each through the library the C interface wraps, for operators running training jobs.
They build with `-D UFORM_BUILD_TOOLS=ON` beside `-D UFORM_BUILD_TRAIN=ON`, and land at the build root beside the suites.

## Commands

Each binary does one job, and `--help` prints its flags:

| Command                                 | Job                                                                 |
| :-------------------------------------- | :------------------------------------------------------------------ |
| `uform_base --tier <name>`              | Trains a tier on a mixture and writes checkpoints                   |
| `uform_eval <checkpoint>`               | Checks the embeddings, or calibrates the choice head                |
| `uform_grow <in> <out> --deepen`        | Doubles a checkpoint's depth or width, verified against the source  |

## Training

`uform_base` trains a tier on a `--mixture`, a mixture JSON from `scripts/mixtures/` or the synthetic `tokens` or `omni` draw, under the `--objective` it names, and writes `--checkpoint` on cadence and at the end:

```bash
uform_base --tier small --mixture scripts/mixtures/text_contrastive.json --objective contrastive --checkpoint small.safetensors
```

`--choices-weight` also trains calibrated choices through the byte decoder: a softmax over each item's legal bytes alone, scored by a soft cross-entropy and a Brier term that `--brier-weight` weighs.
The regularizer, pair-loss and late-interaction flags are described with their math in [`include/uform/train/README.md`](../include/uform/train/README.md).

## Checkpoint Checkup

`uform_eval <checkpoint>` with no task encodes `--batch` generated items of every modality the checkpoint serves, texts, images and audio, and prints one `PASS` or `FAIL` line per check:

```bash
uform_eval small.safetensors --gpu 0
```

- `finite`: every embedding is finite.
- `repeat`: the batch encoded again gives every row bitwise.
- `packing`: each row of the batch, and of the batch reversed, is nearer by cosine to its item encoded alone than to any other, and no two items share a row.
- `influence`: changing an item's last byte, central patch or last frame changes its row, unless the item was truncated, and a text is truncated exactly when it outgrows the context the model describes.
- `gpu`: with `--gpu`, each row is nearest its own row from a copy of the checkpoint loaded onto the host.

The criteria are bitwise equality or nearest neighbours, never a tolerance, and the drift beside them in BFloat16 units only informs.
A diagnostics line per modality follows, as `text: rank 0.41 | cos 0.12 ± 0.08 | prefix 64/128/256 kept 0.71/0.83/0.92`: the effective rank of the rows over the batch or the dimensions, their mean pairwise cosine and its spread, and per Matryoshka prefix the share of rows whose nearest neighbour matches the full width's.
A modality the checkpoint lacks prints `SKIP`, and so does video, whose clips the C interface takes only encoded.
The checkup exits with 0 when every check passes and with 1 when any fails.

## Choice Calibration

`uform_eval <checkpoint> --calibrate` fits one inverse temperature per question type on held-out choices through the C interface, on host threads or in the VRAM of the GPU `--gpu` names:

```bash
uform_eval small.safetensors --calibrate choices.jsonl --output calibrated.safetensors --gpu 0
```

It prints each group's negative log-likelihood and top-choice calibration error before and after.
It writes the checkpoint again with the fitted temperatures as `choices.inverse_temperatures`, which `uform_text_choose` reads, and a checkpoint without them chooses at an inverse temperature of 1.
Retrieval benchmarks on COCO, MSR-VTT, Clotho and COCO-SM run in [EmbedEval](https://github.com/ashvardanian/EmbedEval).

## Checkpoint Growth

`uform_grow <in> <out> --deepen` or `--widen` runs one function-preserving Net2Net step offline.
Deepening inserts identity blocks with zeroed out and down projections, and widening duplicates the residual stream as `[x, x]` with the input-side columns halved.
It keeps the output only if its embeddings reproduce the source's to a cosine of 0.9999, which is how each tier warm-starts from the one below.

## Flags

Flags are long kebab-case words whose value follows as the next argument or after `=`, as `--steps 200` or `--steps=200`.
Counts are plain integers, reals like `5e-4` are non-negative, seeds are 32-bit or `random`, and switches like `--eager` take no value.
Enumerators read through the C name tables, so `--objective` takes `masked`, `contrastive` or `joint` as `uform_objective_name` spells them.
`--help` prints every flag with its placeholder, its meaning and its variable.

Every flag reads its default from `UFORM_<FLAG>`, its name upper-cased with dashes as underscores: `UFORM_TIER=tiny` stands for `--tier tiny`, and a switch's variable takes `1`, `0`, `true` or `false`.
The command line overrides the variable.

## Exit Codes

Every binary exits with one of 3 codes:

- `0`: the run finished.
- `1`: a flag, a variable or the run failed, with one line saying why, as `--batch="0" does not parse, expected a positive count`.
- `130`: a SIGINT or SIGTERM stopped the run.

Every step of a long run prints `<phase>: <completed> of <total> <unit>` at most once a second, as `train: 120 of 1000 steps`, `calibrate: 2048 of 20000 choices` or `checkup: 3 of 12 checks`, and the library's own progress reports print through the same line.
The first signal stops the run at its next barrier: `uform_base` before its next step, writing the checkpoint at the steps completed, `uform_eval` between calls, writing no calibrated checkpoint, and `uform_grow` between blocks or check encodings, deleting its unverified output.
Each then prints `stopped in <phase>` and exits with 130, and a second signal ends the process at once.
A `uform_base` run across hosts keeps the default disposition, since one host leaving the step loop alone would strand its peers.
