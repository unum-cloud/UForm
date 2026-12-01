/**
 *  @file javascript/uform.ts
 *  @author Ash Vardanian
 *  @date October 18, 2026
 *  @brief Distributed training and inference engine for multi-modal perception, for Node.
 *
 *      The package entry point: it binds the Node addon, and re-exports one module per C
 *      header underneath, so a caller imports `@unum-cloud/uform` and nothing deeper. Browsers
 *      import `@unum-cloud/uform/wasm` instead.
 */
import { loadAddon } from "./library.js";
import { type Scalar, backend, bind, scalarCode } from "./types.js";

bind(loadAddon());

export {
  Arena,
  ArenaView,
  Deferred,
  Executor,
  LateInteractionSide,
  Modality,
  Mood,
  Negatives,
  Objective,
  PairLossForm,
  Scalar,
  Status,
  gpuDevices,
} from "./types.js";
export type {
  ArenaDescription,
  ExecutorForRamConfig,
  ExecutorForVramConfig,
  GpuDevice,
  GpuVendor,
  HostAccess,
  MultimemTier,
  UFormError,
} from "./types.js";
export { Outputs, Probabilities, Rows, States } from "./encode.js";
export type { ChooseConfig, Chosen, EncodeConfig, EncodeStats, Encoded, Pixels, Tape } from "./encode.js";
export { Model, ModelDeferredOn, ModelOn } from "./model.js";
export type { ModelDescription, ModelLoadRamConfig, ModelLoadVramConfig } from "./model.js";
export { Mesh, Trainer, TrainerDeferredOn } from "./train.js";
export type {
  BatchShape,
  Choices,
  Contrastive,
  Edges,
  LateInteraction,
  Masking,
  MeshDescription,
  MeshOptions,
  Schedule,
  Stepped,
  TrainerBatch,
  TrainerConfig,
  TrainerStepConfig,
} from "./train.js";
export type { Offsets, ProgressCallback } from "./library.js";

/** Whether the linked library was built with training. Calls `uform_training_compiled`. */
export function trainingCompiled(): boolean {
  return backend().trainingCompiled();
}

/** The library's version, as the release tooling stamped it. Calls `uform_version_name`. */
export function version(): string {
  return backend().version();
}

/** The hardware capabilities this binary was compiled with,
 *  comma-separated. Calls `uform_capabilities_compiled`. */
export function capabilitiesCompiled(): string {
  return backend().capabilitiesCompiled();
}

/** Whether this build's encoder compiles block products in `scalar`, so a
 *  model loads in it. Calls `uform_encoder_dtypes_compiled`. */
export function encoderDTypeCompiled(scalar: Scalar): boolean {
  return ((backend().encoderDTypesCompiled() >> scalarCode(scalar)) & 1) === 1;
}

/** The hardware capabilities the current machine offers at runtime,
 *  comma-separated. Calls `uform_capabilities_available`. */
export function capabilitiesAvailable(): string {
  return backend().capabilitiesAvailable();
}
