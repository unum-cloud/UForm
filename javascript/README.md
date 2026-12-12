# UForm for JavaScript

UForm encodes text, images, video and audio into embeddings USearch indexes as they are.
The JavaScript SDK has two backends behind one TypeScript API: a Node-API addon over the C library, and a WebAssembly build of the same library for browsers.
The WebAssembly build is how the smallest models sit inside a page, computing on the visitor's CPU with no server round trip.

## Installation

Install from npm, for Node.js and for browsers alike:

```bash
npm install @unum-cloud/uform
```

The package ships prebuilt addons under `prebuilds/`, and the `uform.mjs` and `uform.wasm` pair for browsers under `javascript/dist/wasm/`.

## Quickstart

The Node addon and the browser build share one API, so the same verbs open both.

### Node

Encode two captions and a photo into one space, then pick the caption closest to the photo:

```js
import { readFileSync } from "node:fs";
import { Arena, Executor, Model } from "@unum-cloud/uform";

const executor = Executor.forRam();     // the threads every receiver names
const textsArena = new Arena(executor); // a call rewinds its arena, so two outputs need two
const imagesArena = new Arena(executor);
const model = Model.loadRam("model.safetensors", { executor });

const captions = ["a cat on a mat", "a sunrise over the bay"];
const texts = model.on(executor).textEncode(captions, textsArena).embeddings;
const photo = await model.deferred(executor).imageEncode([readFileSync("cat.png")], imagesArena); // or: call.wait()
const image = photo.embeddings.row(0); // a Float32Array over the arena, the model's dimensions wide

const cosine = (text) => { // embeddings come unnormalized
  let dot = 0, textNorm = 0, imageNorm = 0;
  for (let i = 0; i !== image.length; ++i) dot += text[i] * image[i], textNorm += text[i] ** 2, imageNorm += image[i] ** 2;
  return dot / Math.sqrt(textNorm * imageNorm);
};
const best = cosine(texts.row(1)) > cosine(texts.row(0)) ? 1 : 0;
console.log(`'${captions[best]}' describes the photo best`);
```

### Browser

The browser build computes on the calling thread, so every call blocks and a deferred receiver answers a call that is already final.
Decode media with the platform, through a canvas or the Web Audio API, then hand the pixels and samples to UForm.

```js
import { initialize, Arena, Model } from "@unum-cloud/uform/wasm";

await initialize(); // loads the uform.mjs and uform.wasm the package ships
const model = Model.loadRamBuffer(await (await fetch(url)).arrayBuffer());
const arena = new Arena();

const context = canvas.getContext("2d");
const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
const encoded = model.imageEncodePixels([pixels], arena);
const texts = model.textEncode(["a small red panda"], arena);
```

A bundler that relocates the module passes its factory or URL to `initialize`.
Encoded media, VRAM, the mesh and the trainer report `unsupported` in the browser build.

## Encoding

Every verb keeps the pooled embeddings by default.
Ask for the final-norm states too, one row per token kept, with the `outputs` flags:

```js
const { embeddings, states, stats } = model.textEncode(texts, arena, {
  outputs: Outputs.Embeddings | Outputs.States,
  outputsScalar: Scalar.BF16,
});
const tokensOfFirst = states.item(0); // rows from states.offsets[0] up to states.offsets[1]
console.log(stats.truncated, stats.tokens);
```

A checkpoint with a token head also lands unit token vectors for late-interaction reranking, `tokenWidth` wide and sharing the states' offsets:

```js
const { tokenWidth } = model.describe(); // zero without a token head, which answers `unsupported`
const { tokenVectors } = model.textEncode(documents, arena, { outputs: Outputs.TokenVectors });
```

Images, clips and recordings arrive encoded, as JPEG, PNG, WebP, MP4, WebM, WAV, FLAC, MP3 or Opus files:

```js
import fs from "node:fs/promises";

const images = model.imageEncode([await fs.readFile("panda.jpg")], arena);
const clips = model.videoEncode([await fs.readFile("panda.mp4")], arena);
const recordings = model.audioEncode([await fs.readFile("panda.wav")], arena);
```

Or decoded, as RGB or RGBA pixels with their shape, and as mono samples with their rate:

```js
const pixels = model.imageEncodePixels([{ data: rgb, width: 640, height: 480 }], arena);
const samples = model.audioEncodeSamples([new Float32Array(16000)], 16000, arena);
```

## Choices

A checkpoint with the byte decoder scores closed sets of single-byte choices in one forward, each item's probabilities summing to one:

```js
const { probabilities } = model.textChoose(["keep this candidate?", "expand which neighbor?"], ["yn", "ABCD"], arena);
const [keep, drop] = probabilities.item(0);
```

## Models

Dispatch picks a CPU or GPU class on its own, and `cpuClassCeiling` or `gpuClassCeiling` caps it by name at the best class under it the hardware runs:

```js
for (const { name, gpuClass, memoryBytes } of gpuDevices()) console.log(name, gpuClass, memoryBytes);
const portable = Model.loadRam("model.safetensors", { cpuClassCeiling: "intel-haswell" });
console.log(portable.describe().cpuClass); // "intel-haswell" on an AVX2 machine, "serial" on an Arm one
```

## Training

Training runs on GPUs through the Node addon.
A run's processes join a mesh once, and each trainer holds it until freed.

```js
import { Executor, Mesh, Trainer, Objective, Modality, PairLossForm, LateInteractionSide } from "@unum-cloud/uform";

const gpus = Executor.forVram();
const mesh = Mesh.bootstrap(gpus, { hostDomainIndex: 0, hostDomainCount: 2, directory: "/shared", job: "run-1" });
const trainer = Trainer.initVram(
  gpus,
  { depth: 12, hidden: 512, batch: { maxRowsPerDevice: 64 }, objective: Objective.Joint, schedule: { steps: 100000 } },
  mesh,
);
const { stats } = trainer.step({
  modalities: [Modality.Text, Modality.Image],
  contents: ["a small red panda", jpeg],
  relations: { attract: { offsets: [0, 1, 2], ids: [1, 0] } },
});
await trainer.deferred().save("checkpoint.safetensors"); // or: call.wait()
```

A `lateInteraction` term trains the token head over items whose `sides` name them queries or documents, and a `choices` term trains the byte decoder on each item's legal bytes and their target probabilities:

```js
const reranker = Trainer.initVram(gpus, {
  depth: 12,
  hidden: 512,
  objective: Objective.Contrastive,
  schedule: { steps: 100000 },
  batch: { maxRowsPerDevice: 64, maxChoicesPerItem: 16 },
  lateInteraction: { weight: 1, pairLoss: PairLossForm.Ranked },
  choices: { weight: 1 },
});
reranker.step({
  modalities: [Modality.Text, Modality.Text],
  contents: ["red panda diet", "Red pandas eat bamboo."],
  sides: [LateInteractionSide.Query, LateInteractionSide.Document],
  choices: ["yn", ""],
  choiceTargets: [Float32Array.of(0.9, 0.1), new Float32Array()],
  relations: { attract: { offsets: [0, 1, 2], ids: [1, 0] } },
});
```

The choices take the shape `textChoose` takes, and their targets the shape of the `Probabilities` it answers, so one model's probabilities can train another as they land.
Every batch, `contents` and `choices` alike, also takes a packed `{ data, offsets }` tape, which the Node addon reads in place when its offsets are a `BigUint64Array`, so it must stay unchanged until the call is final; an array of entries is first gathered into one tape, the one copy that path makes.

## Receivers & Deferred Calls

The same verbs run on the calling thread with no receiver, and block on an executor through `on`:

```js
const here = model.textEncode(["a small red panda"], arena);
const there = model.on(executor).textEncode(["a small red panda"], arena);
```

`model.deferred(executor)` answers a `Deferred` instead, which `await` resolves, as the Quickstart shows.
The rules every binding shares, such as contention and when the library reads inputs, are in the [C guide](../c/README.md#receivers--deferred-calls).

## Executors

A model on GPUs takes a VRAM executor and lands its outputs in device memory, which no host view reads:

```js
const gpus = Executor.forVram({ devices: [0, 1] });
const resident = Model.loadVram("model.safetensors", { executor: gpus, devices: [0, 1] });
```

Device ordinals are positions in `gpuDevices()`, NVIDIA devices first, then AMD, then Apple.
What an executor owns, and why it runs one call at a time, is in the [C guide](../c/README.md#executors).

## Arenas

Every output whose length scales with the call lands in an arena, and the verb answers views into it rather than copies.
Each call rewinds the arena it is given, detaching the buffers under the previous call's views, so a stale view refuses its reads with `invalid-argument` instead of reading another call's memory.
An arena never outlives the executor that made it, so `arena.free()` comes first, a `using` executor is declared before its arenas, and an arena from `new Arena()` lives until it is freed.

```js
const first = model.textEncode(["first"], arena);
const second = model.textEncode(["second"], arena);
first.embeddings.data; // throws: the arena was rewound
```

The rewind and one-call-at-a-time rules every binding shares are in the [C guide](../c/README.md#arenas).

## Errors

Every error has a `code` from the `Status` enum, spelled as the C library names it, so a caller branches on the identity of the fault:

```js
import { Model, Status } from "@unum-cloud/uform";

try {
  Model.loadRam("missing.safetensors");
} catch (error) {
  if (error.code === Status.Io) console.log("no such checkpoint");
}
```

The [C guide](../c/README.md#errors) lists what each status means.

## Design

The SDK is a thin layer over the C interface, one module per header: `types`, `model`, `encode` and `train`.

- One method per exported verb, spelled as in C: `textEncode` calls `uform_text_encode`.
- The receiver chooses and the verb stays: `model.textEncode` runs on the calling thread, `model.on(executor).textEncode` blocks on an executor, and `model.deferred(executor).textEncode` answers a `Deferred`.
- A `Deferred` is `PromiseLike` and `Disposable`: `await` polls `status` between turns of the event loop, `wait` blocks the calling thread, `status` polls, and disposing one waits until it is final.
- Every output verb takes an arena and answers views into it, detached when the arena rewinds or is freed.
- Statuses, scalars, moods, modalities, objectives, negatives, pair-loss forms and late-interaction sides are string enums spelled as their C names.
- CPU and GPU classes cross as the strings the C name tables spell, and multimem tiers and GPU vendors come back as string unions of their C names.
- The SDK starts no threads, occupies none, and keeps no queues or caches.
- A progress handler runs only on the calling thread, so only a model's own verbs take one.
- Blocking calls look as they would without asynchrony, deferred calls reach the same verbs through the language's own idioms, and neither costs anything until used.
- The browser build lays every argument structure into the module's heap at offsets computed once from the C headers, runs it with a `NULL` executor, and copies its outputs out before the next call can grow the heap.
- The suite runs against the stand-in library, and against the real library with the tiny checkpoint.
