# verification crate

The verification crate owns trace recording, TLA+ validation, and the shutdown workflow that ties them together.

- The main process starts the trace monitor, shares senders with local workers, and sends the same sender to the content and net processes after IPC bootstrap.
- Trace specs live under `verification/tla_specs/`, and recorded NDJSON logs plus TLC working files live in temporary directories that are removed after validation.
- `VerificationRun::finish()` requires all top-level `TraceSender` clones to be dropped so shutdown can observe channel closure and complete.
- Verification uses the local TLA+ Toolbox jar at `/Applications/TLA+ Toolbox.app/Contents/Eclipse/tla2tools.jar` by default.
- `./verification/verify-specs.sh` is the canonical end-to-end verification: it starts the embedder headless with TLA+ tracing, runs a WebDriver session through the trace pages under `verification/` (a page with a nested iframe, the port workflow page, a page whose canvas commits outrun a blocked content event loop, a page playing a video, a page with a pending animation frame callback, a page whose worker canvas outruns a blocked document, a page whose child navigables navigate concurrently, a page whose document load lifecycle — a head style sheet, a deferred external script, two delayed images — the Navigation model records, a page that drives the File System workflow in a window and a dedicated worker, and a page that puts a file-referenced record into IndexedDB while a later file system request arrives), collects trace events, and validates all specs (Navigation, RenderingOpportunity, …) against their models. Each page is settled before the next navigation, since a page reached by the next navigation stops recording its step.
- Both verification scripts rebuild every helper they spawn (embedder, content, net, graphics); keep that list complete, since a stale helper can leave the embedder blocked in shutdown (see `AGENTS.md`, "IPC wire format consistency").
- `webdriver-screenshot-check` decodes WebDriver screenshots with the `image`
  crate, which no other target in this crate uses. It is therefore behind the
  `screenshot-check` feature (`cargo run -p verification --features
  screenshot-check --bin webdriver-screenshot-check`), so the graphics process
  — which reaches this crate through `ipc_messages` — does not compile an image
  decoder on its macOS fast path.
- `./verification/verify-navigation.sh` is the hyperlink-navigation flow: it drives one link click (`StartupExample.html` → `navigated.html`) and treats successful `Navigation` TLA+ validation as the acceptance criterion. On failure, the human-readable report includes the failing NDJSON entry, preceding context entries, and the full TLC counterexample trace.

## Specs

| Spec | Events traced (producer) | Validates |
|---|---|---|
| `Navigation` | content `ContentCreateChildNavigable`/`ContentCreateTopLevelNavigable`/`ContentCompleteNavigableCreation`/`StepsToFireBeforeUnload`, UA `UserAgentCreateNavigable`/`UserAgentCompleteNavigableCreation`/`ObtainSimilarOriginWindowAgent`/`ReuseActiveWindow`/`DestroyChildNavigable`/`Navigate`/`SetOngoingNavigation`/`CheckIfUnloadingIsCanceled`/`AbandonNavigation`/`FinalizeCrossDocumentNavigation`, and content `ParsingDone`/`DomContentLoaded`/`NothingDelaysLoad`/`DocumentLoad` for the document load lifecycle | the navigable/navigation state machine, including the two-step creation of a navigable under both initiators, several navigations in flight at once, and every document's browsing context group, origin, site and agent cluster; and the asynchronous points of each document's load lifecycle |
| `RenderingOpportunity` | UA `CreateFrame` (the navigable-creation part of the navigation path, traced from the creation paths) /`NoteUiStateUpdate` (including the next cycle's notes an animating composition makes)/`RenderingOpportunity`/`RenderStarted` (the cycle's deadline is armed at graphics), content `UpdateTheRendering`, graphics `FrameStored` (a frame was stored under its own navigable id; the top-level frame's store satisfies the render cycle's deadline) / `GraphicsComputed`/`Deadline`/`OutOfBandComputed` (the event name is the composition kind, traced immediately before the frame is sent) and `FrameDropped` (a frame from a superseded cycle, under its own navigable id), UA `MissedFrame` | the render cycle documented in `user_agent/README.md` ("Rendering pipeline"): the rendering-opportunity gate, update the rendering, the three composition kinds, and the depth of the updates the user agent holds |
| `IndexedDB` | content `IDBFactoryOpen`/`IDBFactoryDeleteDatabase`/`IDBFactoryDatabases`/`IDBDatabaseTransaction`/`IDBDatabaseClose`/`IDBDatabaseCreateObjectStore`/`IDBDatabaseDeleteObjectStore`/`IDBObjectStoreCreateIndex`/`IDBObjectStoreDeleteIndex`/`IDBTransactionCommit`/`IDBTransactionAbort`/`AsynchronouslyExecuteRequest`/`AsynchronouslyExecuteRequestAgain`, net `AddToConnectionQueue`/`CreateTransaction`/`UpdateParallelStoreAndIndexSets`/`AddToParallelRequestList`/`DispatchExecuteRequest`/`BeginCommitATransaction`/`AbortATransaction`/`RecordTransactionCommitted`/`SetClosePendingFlag`/`RecordDispatchedVersionChangeEvent`/`SnapshotTheSetOfDatabases`/`DescribeDatabase`/`CompleteDescribeDatabase`/`OpenADatabaseConnection`/`DeleteADatabase`/`WaitForAllEventsToBeFired`/`UpgradeADatabase`/`ExecuteRequest`/`StartATransaction`/`WriteOutstandingChanges`/`WaitForUpgradeTransactionToFinish`/`FinishDeletingADatabase`/`CloseADatabaseConnection`/`ForceCloseADatabaseConnection`/`RequestEventFinished`/`TransactionInactive`/`CopyRequested`/`CopyBytesDelivered`/`AutomaticallyCommitATransaction`, content `FireUpgradeNeededEvent`/`FireEventAtOpenRequest`/`FireVersionChangeEvent`/`FireASuccessEvent`/`FireAnErrorEvent`/`FireAbortErrorAtRequest`/`AbortTransactionSteps`/`FireCompleteEvent`/`FireAbortEvent`/`FireCloseEvent`/`SettlePromise`/`ReturnFromUpgradeNeededHandler`/`ReturnFromVersionChangeHandler`/`ReturnFromSuccessHandler`/`ReturnFromErrorHandler`/`ReturnFromCompleteHandler`/`ReturnFromAbortHandler`/`ReturnFromOtherHandler`/`CleanupATransaction` | the Indexed Database state machine from `IndexedDB.tla` (the design document's model): connection queues, open/upgrade/blocking waits, upgrade transactions, request execution and transaction commit, with transaction ids aliased from the implementation's ids to the model's creation sequence, and the copy pairing for requests whose stored value references file bytes |
| `MessagePort` | content `NewChannel`/`PostMessage`/`ReceiveMessage`/`Transfer`/`TransferReceive`, UA `RouteMessage`, content `RunTask` (the last two are the implementation-level routing/task events, skipped by the coarse trace consumer) | the cross-process port workflow mapped to the HTML spec's channel messaging steps: channel creation, the FIFO port message queue ordering (each `ReceiveMessage` pop is checked against the abstract queue head), and the transfer/transfer-receive transitions |
| `FileSystem` | content `StorageManagerGetDirectory`/`FileSystemDirectoryHandleGetFileHandle`/`FileSystemDirectoryHandleRemoveEntry`/`FileSystemFileHandleCreateWritable`/`WriteAChunkWithBufferSource`/`WriteAChunkWithFile`/`CloseAlgorithm`/`WriteAChunkRejectedInScript`/`WritableStreamAbort`/`FileSystemFileHandleCreateSyncAccessHandle`/`FileSystemSyncAccessHandleRead`/`FileSystemSyncAccessHandleWrite`/`FileSystemSyncAccessHandleClose`/`FileSystemFileHandleGetFile`/`BlobGetStream`/`RunTask`/`ResumeWorker`/`Unload`, net `StartFileSystemOperation`/`GetDirectorySteps`/`GetFileHandleSteps`/`RemoveEntrySteps`/`CreateWritableSteps`/`WriteAChunkSteps`/`WriteCopyChunk`/`CloseAlgorithmSteps`/`AbortAlgorithmSteps`/`CreateSyncAccessHandleSteps`/`ReadSteps`/`WriteSteps`/`CloseSteps`/`GetFileSteps`/`GetStreamSteps`/`ReadChunk`/`ReleaseEnvironment` | the File System Standard state machine from `FileSystem.tla`: per-storage-key file system queues and worker-pool operation dispatch/completion, locators, entries and locks, writable streams, sync access handles, get stream reads, script/parallel task queues and worker resumption, in a window, a child frame on a second storage key, and a dedicated worker |

### WebGPU scope

`WebGPU.tla` models the WebGPU timelines and object lifecycle:

- Content timeline: there is one content timeline queue per global using
  GPU (`client.uuid` in the trace). Script-visible WebGPU objects live in
  `scriptObjects` (`scriptKinds`, `scriptDevices`, `scriptDeviceAdapter`,
  `scriptTimelines`). Script calls are enabled by conditions on script objects
  alone and append a message to the target device's device timeline queue.
  The content resolution actions consume `contentTimelineQueues` in order and
  perform every promise completion in the model: `AdapterCreated`,
  `DeviceCreated`, `ResolveObject`, `MapAsyncRejectedCall`,
  `DeviceLostResolved`, `UncapturedError`, and `Settle` (with
  `completedRequests` updated only by these content actions). `Settle`
  consumes a content completion message with the same resolved/rejected
  outcome or settles a request already marked complete; it has no
  content-only map shortcut, so a map settles only from a
  `MapComplete`/`MapCompleteOnLoss`/`MapAsyncDevice` message or the direct
  rejection in `BufferUnmapCall`/`MapAsyncRejectedCall`. `CreateObject` carries
  the `mappedAtCreation` flag and installs the write mapping on the content
  timeline, before any device step; `Create` reads the flag from the
  `createObject` message and sets the buffer's device-timeline internal state
  to unavailable (createBuffer device step 1.1). `MapAsyncRejectedCall`
  enqueues the `mapAsyncEarlyReject` device message so `MapAsyncEarlyReject`
  runs the device timeline early-reject steps named by content step 2.1
  (distinct from the content timeline map failure steps). `BufferUnmapCall` models the content
  timeline steps of `GPUBuffer.unmap`: rejecting the pending map, detaching
  the mapping's ArrayBuffer views, clearing the active mapping, and issuing
  the device timeline steps; `GetMappedRangeCall` records mapping view
  creation within `QueueBound`. `AdapterCreated`, `DeviceCreated`,
  `ResolveObject`, `MapCompleteOnLoss`, `WorkDoneCompleteOnLoss`,
  `MapAsyncDevice`'s direct lost/error continuation, and `Settle` do not use
  a promise-ordering guard; the ordering invariants check the recorded
  settlement order instead.
- Device timeline: there is one device timeline queue per device timeline
  (adapter and device initialization use the new object's id until the
  content device wrapper exists; device operations use the owning device's
  id). It consumes `deviceTimelineQueues`, creates and updates internal
  objects (`owners`, `kinds`, `invalid`, `lost`, `destroyed`, `unavailable`,
  `dependencies`), appends Queue-timeline jobs (`queueTimelineQueues`) for
  the wgpu calls that enqueue work, and appends the content-timeline steps
  issued by device loss and device-lost listener completion. `waits` records
  the mapAsync and onSubmittedWorkDone waits: `MapAsyncDevice` records the
  buffer's last-use job number and the queue's last appended job number as
  the allowed point range; `OnSubmittedWorkDoneDevice` records the last
  appended job number; `WaitSatisfied` accepts a wait when an allowed point
  has run (`QueueExecuted`). `Submit` validates and appends one `submit` job
  for the whole command buffer list (an empty list holds nothing); `WriteBuffer`,
  `WriteTexture`, and `UnmapDevice` append their queue jobs when accepted;
  `MapAsyncDevice` creates a map wait instead of a queue job. `UnmapDevice`
  cancels an active map wait for the buffer (the cancelled callback emits no
  trace event) and has a cancel path that consumes an `unmap` message
  without the unavailable assertion when content cancelled a pending map
  whose validation failed. Device actions that fail validation call the
  `DispatchErrorEffect` and `GenerateValidationErrorEffect` helpers
  synchronously: the error is appended to the current matching error scope,
  or, when no scope matches, the helper appends the pending error and queues
  its content-timeline `uncapturedError` message. Only the queued content
  steps run later (`UncapturedError`); the device-side generate/dispatch steps
  are not separate scheduled actions. `DispatchError` is the standalone
  device-timeline entry for wgpu backend errors drained outside a modeled
  operation. `MapComplete` and `WorkDoneComplete` end waits whose point has
  run while the device is live; `MapCompleteOnLoss` and
  `WorkDoneCompleteOnLoss` end waits after device loss. Earlier
  `onSubmittedWorkDone` waits and earlier unsettled `mapAsync` waits guard
  `WorkDoneComplete`/`WorkDoneCompleteOnLoss` to preserve promise ordering;
  a map promise rejected by `unmap()` is already in `Settled`, so its wait
  holds nothing back. `LoseDevice` marks the device lost, invalidates it,
  clears pending device events, and leaves waits for the loss actions to end.
  `AdapterReady`, `DeviceReady`, `PipelineComplete`, and
  `CompilationInfoComplete` are Device timeline continuations of the
  asynchronous wgpu calls started by device timeline steps, tracked in
  `pendingDeviceTimelineEvents`; they are not queue timeline steps.
- Queue timeline (wgpu): there is one queue timeline queue per GPUQueue
  (`queueTimelineQueues`). Jobs are numbered in append order (`queueLastJob`)
  and each queue step action (`QueueSubmitSteps`, `QueueWriteBufferSteps`,
  `QueueWriteTextureSteps`, `QueueUnmapWriteSteps`) removes the head job and
  records `QueueExecuted`, updating `ran` for submit command buffers. A
  completion issues the resulting steps: resolution steps append a message to
  the owning global's content timeline queue, while device-timeline
  continuations run directly. `completedRequests` and promise settlement
  never change on the queue or device timeline.

Adapter, device, queue and resource creation, script method calls
(`destroy`, `unmap`, `pushErrorScope`, queue writes and submits, buffer
mapping, shader compilation info, async pipeline creation), and device loss
are separate traced actions. A script method can run only after the content
timeline created its target object, and a device-timeline action can run only
after the backend object exists.

The model does not describe descriptor validation, limits, shader compilation,
or GPU execution; an `errored` outcome means the device timeline generated a
validation error. Trace validation reports whether the content and graphics
processes kept each constraint in the recorded run.

`Init` is `EmptyInit \/ PrecreatedInit`. `Spec` and `LivenessSpec` start from
`PrecreatedInit` (adapter, device and queue already present) so device
operations are reachable immediately. The small configurations each target
one concern and finish in seconds:

- `WebGPU.cfg` runs `SafetySpec` over the reduced `SafetyNext` object
  lifecycle action set with two free object ids after the adapter and queue and
  `QueueBound = 3`; `WebGPULiveness.cfg` checks `PromisesSettle` over the
  reduced `LivenessNext` action set including `LoseDevice` and
  `DeviceLostResolved`.
- `WebGPUEmpty.cfg` starts from `EmptyInit` with the reduced `DeviceInitNext`
  action set, so `RequestAdapterCall`, `RequestDeviceCall`, and the device
  creation continuations are model checked.
- `WebGPUMapWorkDone.cfg` checks the ordering invariants over the reduced
  `MapWorkDoneNext` action set (map/work-done calls, device steps, buffer map
  state, completions, and unmap cancellation);
  `WebGPUMapWorkDoneLiveness.cfg` checks `PromisesSettle` over the smaller
  `MapWorkDoneLivenessNext` action set.
- `WebGPUQueueJobs.cfg` checks empty submit and submit/write job progress over
  the reduced `QueueJobsNext` action set with both successful and rejected
  submits, so a second submit of an invalidated command buffer reaches the
  error branch with `QueueBound = 2`.

`./verification/verify-webgpu-base-specs.sh` runs all these base
configurations, and `verify-specs.sh` invokes it after trace validation.

#### WebGPU action preconditions and postconditions

In `WebGPU.tla` an action's guard is its precondition and its primed
assignments are its postcondition. A content-timeline action is enabled by
conditions on script objects (or the head of `contentTimelineQueues` for a
resolution action) and appends a device message; a device-timeline action
consumes the head of `DeviceQueue(device)`; a queue-timeline completion removes
a job from `QueueTimeline(queueId)`. The tables below map each guard and each
state change to the spec step or condition it implements, and record the
places where the model is not a literal transcription.

Model-only bookkeeping: `QueueBound` caps every queue and stack for
finiteness; `errored` and `outcome` arguments are the error/success results
observed from code and wgpu, with `errored => device \notin lost`; the
`accepted*` and `*Violations` sets record what the run did so the invariants
can check it; `lostResolved` records the `device.lost` resolution separately
because that promise is not one of the method calls in `calls`/`settles`.

Content timeline actions:

| Action | Precondition (guard) | Postcondition (primed state) | Non-direct mapping |
|---|---|---|---|
| `RequestAdapterCall` | fresh promise and adapter id (steps 1–2) | call record plus `requestAdapter` device message (steps 2–4) | step 1's current timeline is stored on the call record; the adapter id doubles as the device timeline id until a device exists |
| `RequestDeviceCall` | adapter has a timeline; fresh promise and device id; adapter id on the call (steps 1–3) | call record plus `requestDevice` device message (step 4; return step 5 implicit) | `requiredFeatures`/`requiredLimits` rejection is not modeled; early rejection settles the promise without a device step |
| `MapAsyncCall` | buffer unmapped with no pending map; device/buffer agreement; mode is read or write (steps 1–3) | call record, `scriptPendingMaps` entry (step 4), `mapAsync` device message (step 5; return step 6 implicit) | range-size defaulting and content-side argument checks happen before the trace event |
| `MapAsyncRejectedCall` | buffer is mapped or has a pending map (step 2.1) | call record, `mapAsyncEarlyReject` device message (step 2.1), immediate settlement and `completedRequests` entry (step 2.2) | the early-reject device steps run in `MapAsyncEarlyReject`; the rejected error value is not represented |
| `GetMappedRangeCall` | active mapping and no pending map (step 2 conditions) | increments the buffer's mapped-view count (step 6) | steps 2–5 validation, view allocation and detach key are not modeled; the count only lets `BufferUnmapCall` clear views |
| `OnSubmittedWorkDoneCall` | fresh promise; device with a timeline (steps 1–2) | call record plus `workDone` device message (step 3) | return step 4 is implicit; the queue is derived from the device in `QueueOfDevice` |
| `PipelineAsyncCall` (`CreateComputePipelineAsyncCall`, `CreateRenderPipelineAsyncCall`) | fresh promise and pipeline id; device with a timeline (content steps 1–2) | call record plus `createComputePipelineAsync`/`createRenderPipelineAsync` device message (step 3) | two methods share the action; descriptor, layout and shader validation are abstracted into `PipelineComplete`'s outcome |
| `GetCompilationInfoCall` | fresh promise; shader module owned by device (content steps 1–2) | call record plus `compilationInfo` device message (step 3) | return step 4 is implicit; compilation completion is a pending device event |
| `PopErrorScopeCall` | fresh promise; device with a timeline (content steps 1–2) | call record plus `popErrorScope` device message (step 3) | the check steps run in `PopErrorScope` |
| `CreateObject` | fresh object id on the device; kind is a WebGPU interface kind; `mappedAtCreation` only for buffers (create a new WebGPU object steps 2–3; createBuffer content steps 4.2) | script object with device/timeline, write mapping when mapped at creation, plus `createObject` device message carrying the flag | generic over all object kinds; descriptors, labels and creation validation are not modeled; command buffers are created by `Finish` instead |
| `ResolveObject` | head `resolveObject` matches a pending async pipeline call; object owned by device and not yet script-visible (listener step 1.1) | exposes the pipeline script object and settles the promise (step 1.1.1) | success path only; error outcomes settle through `Settle` |
| `AdapterCreated` | head `createAdapter` matches `requestAdapter`; backend adapter exists | exposes the adapter and settles the promise (resolution step 1.1) | the null-adapter outcome (step 1.2) settles through `Settle` |
| `DeviceCreated` | head `createDevice` matches `requestDevice`; backend device and queue exist | exposes device and queue, records the adapter link, settles the promise (content steps 1–5) | created outcome only; failed creation settles through `Settle` |
| `BufferUnmapCall` | buffer script object with a timeline (content step 1 condition) | settles pending map (step 1.1), clears pending map/views/mapping (1.2, 3, 6), enqueues `unmap` device message when mapping or pending existed (step 7) | detach/view bytes (step 3/5) are not modeled; the model follows the code in issuing step 7 when mapping is null but a pending map was rejected, where the spec returns at step 2.1 |
| `BufferDestroyCall` | buffer script object with a timeline | enqueues `destroyBuffer` device message (step 2) | spec step 1 calls `unmap()`; that runs as a separate `BufferUnmapCall`, and the device-side availability clearing is in `DestroyObject` |
| `TextureDestroyCall`, `QuerySetDestroyCall` | texture/query set script object with a timeline | enqueues `destroyTexture`/`destroyQuerySet` device message (content step 1) | the child destroy steps run in `DestroyObject` |
| `DeviceDestroyCall` | device script object with a timeline | enqueues `destroyDevice` device message (content step 2) | spec step 1 unmaps all buffers as separate `BufferUnmapCall` events and is not folded here |
| `PushErrorScopeCall` | device script object with a timeline; filter is a GPUErrorFilter | enqueues `pushErrorScope` device message with the filter (content step 1) | stack operations run in `PushErrorScope` |
| `QueueSubmitCall` | queue script object with a timeline; every listed command buffer is a script command buffer (content step 1) | enqueues `submit` device message with the command buffer ids | empty lists are allowed and produce no held submit job; validation and invalidation run in `Submit` |
| `QueueWriteBufferCall` | queue and buffer script objects with a timeline (step 7 condition) | enqueues `writeBuffer` device message (step 7) | steps 1–6 (element type, size/offset checks, byte copy) run in content and throw before tracing |
| `QueueWriteTextureCall` | queue and texture script objects with a timeline (step 4 condition) | enqueues `writeTexture` device message (step 4) | steps 1–3 (origin/extent shape validation and byte copy) run in content before tracing |
| `Settle` | promise is called on this timeline, unsettled, has the given resolved/rejected outcome, and either the head `resolveRequest` message names it with that outcome or `completedRequests` already contains it | settles the promise; consumes the message or records completion; clears `scriptPendingMaps`; installs the active mapping on a resolved map result | no content-only map settlement: a pending map settles only from a completion message or the direct rejection in `BufferUnmapCall`/`MapAsyncRejectedCall`; no ordering guard, so `WorkDoneInCallOrder`/`EarlierMapsSettleBeforeWorkDone` check the resulting order |
| `DeviceLostResolved` | head `deviceLost` matches the lost device and is unresolved (content steps 2.1) | consumes the message and records `lostResolved` | `device.lost` is not a call in `calls`/`settles`, so its resolution is tracked separately |
| `UncapturedError` | head `uncapturedError` matches device, kind and the head of that device's pending error queue (content step 1) | consumes the message and pops the pending error (step 1.1) | the code fires every uncaptured error; the spec's optional throttling is not modeled beyond `QueueBound` |
| `UsageScopeEntry`, `UsageScopeResult` | usage is an internal usage; scope has no recorded result yet | records a usage list entry or validation result (usage scope add steps 1–2; usage scope validation) | driven by graphics' wgpu validation calls, not by script-visible methods; `UsageScopesCompatible` checks the recorded results |

Device timeline actions:

| Action | Precondition (guard) | Postcondition (primed state) | Non-direct mapping |
|---|---|---|---|
| `RequestAdapterDevice` | head `requestAdapter` for the call and adapter; not already pending | dequeues the message and marks the request pending | step 1 `featureLevel` check, step 2 downgrade and step 3 adapter selection are folded into the asynchronous `AdapterReady` continuation |
| `RequestDeviceDevice` | head `requestDevice` matches the call, adapter and device; adapter is a valid backend adapter; queue id fresh | dequeues the message and marks the request pending | step 1/2 feature and limit checks are abstracted into `DeviceReady`'s outcome; expired-adapter/lost-device branch is not modeled; step 3.5 consumption happens in `DeviceReady` |
| `OnSubmittedWorkDoneDevice` | head `workDone`; backend device | dequeues; live device records a `workDone` wait at the queue's last appended job number, lost device enqueues a direct resolve message after the earlier-wait ordering guards | the wait point represents device step 1's event on completion of currently-enqueued operations; step 2's listener becomes the content message |
| `GetCompilationInfoDevice` | head `compilationInfo` for the call and module; backend device | live device records a pending device event; lost device enqueues a direct resolve message (device steps 1–2) | shader-module creation completion is abstracted into the pending event resolved by `CompilationInfoComplete`; lost-device resolution follows the skipped-steps rule |
| `UnmapDevice` | head `unmap`; buffer owned with buffer kind; either buffer unavailable (normal path) or not unavailable with no write update (pending-map cancel path) | removes the buffer's map wait (its cancelled callback is untraced); normal path dequeues, appends an `unmapWrite` queue job when a write update is present, removes buffer from `unavailable`; cancel path dequeues without touching unavailable or the queue (device steps 1–4) | step 1 validity is approximated by ownership/kind; step 2's assertion is the `unavailable` guard on the normal path; the cancel path follows content issuing device cancellation steps for a pending map whose validation failed, where the spec's unmap returns before device steps; the queue job represents step 3.1.1's write |
| `Submit` | head `submit` whose command buffer list equals `message.args`; backend queue belongs to the device | validation bookkeeping (step 1), command buffer invalidation (step 2.1), lost-device invalidation; accepted non-empty submits append one `submit` job to the queue timeline | step 3's Queue timeline steps are modeled by `QueueSubmitSteps`; an empty list holds nothing; `errored` dispatches a validation error through `GenerateValidationErrorEffect` inline |
| `QueueSubmitSteps` | backend device and queue not lost; queue head is a `submit` job | removes the head `submit` job, records its job number as executed, adds its command buffers to `ran` | traces the Queue-timeline steps at the assumed execution point right after `queue.submit` |
| `QueueWriteBufferSteps` | backend device and queue not lost; queue head is a `writeBuffer` job for the buffer | removes the head `writeBuffer` job and records its job number as executed | traces the Queue-timeline steps at the assumed execution point right after `queue.write_buffer` |
| `QueueWriteTextureSteps` | backend device and queue not lost; queue head is a `writeTexture` job for the texture | removes the head `writeTexture` job and records its job number as executed | traces the Queue-timeline steps at the assumed execution point right after `queue.write_texture` |
| `QueueUnmapWriteSteps` | backend device and queue not lost; queue head is an `unmapWrite` job for the buffer | removes the head `unmapWrite` job and records its job number as executed | traces the Queue-timeline steps at the assumed execution point right after `buffer.unmap` writes the mapping back |
| `WriteBuffer` | head `writeBuffer`; backend queue belongs to the device | validation bookkeeping (step 1); accepted write appends a `writeBuffer` job (step 2 / queue step 1) | `errored` dispatches a validation error inline; the queue job is consumed by `QueueWriteBufferSteps` |
| `WriteTexture` | head `writeTexture`; backend queue belongs to the device | validation bookkeeping for taint and destroyed texture (step 3); accepted write appends a `writeTexture` job (step 4 / queue step 9) | `errored` dispatches a validation error inline; `validating texture buffer copy` is not modeled; only the object and taint conditions are; the queue job is consumed by `QueueWriteTextureSteps` |
| `MapAsyncEarlyReject` | head `mapAsyncEarlyReject`; device live | dequeues and dispatches a validation error through `GenerateValidationErrorEffect` (early-reject device steps 1–2) | the early-reject device steps generate the error and return without changing backend object state |
| `MapAsyncDevice` | head `mapAsync` for the call, device and buffer | validation bookkeeping for steps 2–3; step 4 sets the buffer unavailable; accepted map records a map wait whose allowed point range runs from the buffer's last-use job to the queue's last appended job; error/lost case dispatches the validation error inline and enqueues a rejection message | range-size defaulting runs in content; step 5's completion is `MapComplete` (live) or `MapCompleteOnLoss` (lost), or the wait is removed by `UnmapDevice` when the map is cancelled |
| `PushErrorScope` | head `pushErrorScope`; device; stack below `QueueBound` | dequeues and pushes a new scope with the filter (device steps 1–3) | the stack bound is model finiteness, not spec |
| `Create` | head `createObject` or async pipeline creation for the device/object/kind; backend device; object not already owned | records owner, kind, dependencies and invalidity bookkeeping; a successful mappedAtCreation buffer enters `unavailable` (createBuffer device step 1.1); synchronous errors dispatch a validation error inline; async pipelines add a pending event | merges the object-creation initialisation steps of every create method; async pipeline creation captures validation errors instead of dispatching them; descriptors, limits and shader compilation are abstracted into `errored` and dependency taint; asynchronous pipeline creation resolves in `PipelineComplete`; contagious invalidity is the dependency set |
| `Finish` | head `createObject` with kind `commandBuffer`; backend device; object fresh | records owner, kind, dependencies and invalidity; adds the object to `commandBuffers` (device steps 1–5); `errored` dispatches a validation error inline | command recording/command-list contents are not modeled, only dependencies and invalidity; validation conditions are abstracted into `errored` |
| `PopErrorScope` | head `popErrorScope`; result constrained by lost, empty stack, or an error in the popped scope | dequeues; enqueues a resolve/reject content message; pops the scope when not lost/empty (device steps 1–5) | lost resolves `null`; empty stack rejects `OperationError`; any item in the scope's error set may be selected, matching the spec's unspecified choice |
| `DestroyObject` | head `destroyBuffer`/`destroyTexture`/`destroyQuerySet` matches the owned object's kind and it is not already destroyed | dequeues; adds to `destroyed`; removes from `unavailable` (the three destroy algorithms' device step 1) | one action covers the three destroy methods; buffer destroy's content `unmap()` is a separate `BufferUnmapCall` |
| `LoseDevice` | backend device not lost; `destroyed` reason needs head `destroyDevice`; `unknown` reason is spontaneous | invalidates/loses the device (step 1); clears pending device events (step 3); queues `deviceLost` and pending compilation-info completion messages (step 2); leaves active waits for `MapCompleteOnLoss`/`WorkDoneCompleteOnLoss` | `unknown` models the backend device-lost event without a script call; `device.lost` is resolved by `DeviceLostResolved` |
| `AdapterReady` | pending requestAdapter event; outcome is adapter or null | enqueues the resolution message; success records the backend adapter and state (remaining steps of requestAdapter) | asynchronous continuation of device step 3; not a Queue timeline step |
| `DeviceReady` | pending requestDevice event; outcome created or operation-error | enqueues the resolution message; success records backend device/queue and consumes the adapter (requestDevice steps 3.4–3.5) | asynchronous continuation of device step 3.4; feature/limit validation outcomes are collapsed into `operation-error` |
| `PipelineComplete` | pending compute/render pipeline event; object owned with matching kind | enqueues the pipeline resolution or error message (pipeline listener steps 1–3) | asynchronous continuation of pipeline creation; not a Queue timeline step |
| `CompilationInfoComplete` | pending compilation-info event; device live | enqueues the resolved message and clears the pending event (device listener step 2) | asynchronous continuation of shader module creation; not a Queue timeline step |
| `MapComplete` | map wait exists; device live; an allowed wait point has run; buffer unavailable and not destroyed; request may already be settled by `unmap()` | removes the wait; runs the live-device wait completion steps 1, 2 Otherwise, 2.2 and 2.3; step 2.4 enqueues the content map-success message unless the request is already settled/uncompleted; `mapped` records `lastUse` in `mapSuccesses` and leaves the buffer unavailable; `failed` restores the buffer to available and enqueues a rejection | standard live branch has only the map success steps; the `failed` outcome models the code's live map-callback failure path (rejecting through the content map failure steps and restoring available), and a cancelled map callback emits no trace because `UnmapDevice` removes its wait |
| `MapCompleteOnLoss` | map wait exists; device lost; request may already be settled by `unmap()` | removes the wait; step 1 sets deviceLost true, step 2.1 enqueues the rejected content message when the request was not already settled | device step 5 completion step 2.1 on device loss; the content failure steps run in content |
| `WorkDoneComplete` | work-done wait exists; device live; an allowed point has run; earlier `onSubmittedWorkDone` waits have ended and no earlier unsettled map wait is active; request unsettled | removes the wait and enqueues the resolved content message (device steps 1–2) | promise-ordering guards implement the `#promise-ordering` constraints before the content timeline settles the promise |
| `WorkDoneCompleteOnLoss` | work-done wait exists; device lost; earlier `onSubmittedWorkDone` waits have ended and no earlier unsettled map wait is active | removes the wait; enqueues the resolved content message when the request was not already settled | device-loss completion of the wait with the same `#promise-ordering` guards |
| `DispatchError` | backend device; live device; captured status matches the current error scope; uncaptured queue below `QueueBound` | records attribution violations; runs `DispatchErrorEffect` to append to the matching scope or queue an uncaptured-error message (device steps 1–2; content steps 1–1.1) | standalone trace entry for wgpu backend errors drained outside a modeled operation; validation errors generated by device actions run the helper inline; the spec's optional event throttling is only a bound |
| `UsageScopeEntry`, `UsageScopeResult` | scope has no result yet; entry usage is internal | records usage entries or the validation outcome | records graphics-side usage scope validations, not a script method; `UsageScopesCompatible` checks the outcome against `CompatibleUsageList` |

For the WebGPU object properties in `#webgpu-objects`, the model covers
`[[device]]` ownership (`owners`, `scriptDevices`), the device-timeline
`[[valid]]` flag (`invalid` and the invalidity invariants), content-timeline
interface objects and their global (`scriptObjects`, `scriptTimelines`), and
per-timeline queue access. Labels, descriptor attributes, descriptor and
pipeline-layout validation, shader compilation, and queue-timeline execution
state stay inside `wgpu` (or are carried as opaque data in content); the
device-timeline queue models the order of the steps our graphics process runs
around those `wgpu` calls, not `wgpu`'s internal object storage.

| Invariant | Constraint |
|---|---|
| `WorkDoneInCallOrder` | `onSubmittedWorkDone` promises of one queue settle in call order |
| `EarlierMapsSettleBeforeWorkDone` | a `mapAsync` promise settles before a later `onSubmittedWorkDone` promise of the same device |
| `MapDependencies` | when a map completes as `mapped`, every job that used the buffer before the `mapAsync` call has run (`QueueExecuted` is at least the recorded last-use job number) |
| `InvalidityContagious` | on a device that is not lost, creating from or using an invalid or foreign object in a submit, queue write, or `mapAsync` generates an error |
| `ResourceStateCheckedAtSubmit` | on a device that is not lost, submitting a command buffer whose used buffer is unavailable or whose used texture or query set is destroyed generates an error |
| `ResourceStateCheckedAtUse` | `writeBuffer`, `writeTexture`, and `mapAsync` require an available buffer, or a live texture, respectively |
| `SubmitCommandBuffersUnique` | a submit listing the same command buffer twice generates an error |
| `ErrorScopesFollowSpec` | an error is captured by the current matching scope, a pop returns an error from the popped scope or null, and an empty stack rejects with OperationError |
| `LostDeviceGeneratesNoError` | no error is generated for a device that is lost |
| `UsageScopesCompatible` | every recorded usage scope validation result agrees with the compatible usage list rules for its stored subresource usage lists |
| `TypeOK` | buffer unavailable/destroyed states are disjoint, every tracked resource, command buffer and completed request belongs to a created object/call, every owned resource belongs to a backend device, and every script device/queue belongs to a created content device |
| `InvalidStaysInvalid` | a run cannot treat an object invalidated earlier as valid: a successful `writeBuffer`, `writeTexture` or `mapAsync` removes that object from `invalid`, so accepting an invalid object violates the property |
| `SettledOnce`, `AllPromisesSettled`, `AllUncapturedErrorsDelivered` | each traced promise settles exactly once, every promise settles, and every uncaptured error is delivered |

`WebGPUTrace.cfg` also checks `MapAndWorkDoneCallsTraced`: the recorded run
must contain a `mapAsync` call followed later by an `onSubmittedWorkDone` call
on the same device, so `WorkDoneInCallOrder` and
`EarlierMapsSettleBeforeWorkDone` are not vacuous. The validation and
invalidity invariants (`InvalidityContagious`, `ResourceStateCheckedAtSubmit`,
`ResourceStateCheckedAtUse`, `SubmitCommandBuffersUnique`,
`ErrorScopesFollowSpec`, `LostDeviceGeneratesNoError` and
`InvalidStaysInvalid`) are checked against the observed trace outcomes; the
base `Next` does not force `errored` to satisfy them. Graphics drains pending
wgpu errors before a traced call and attributes an error to the operation only
when it was raised for that operation's device during the call.

Content traces script calls and settlements (`MapAsyncCall`,
`MapAsyncRejectedCall`, `GetMappedRangeCall`, `OnSubmittedWorkDoneCall`,
`RequestAdapterCall`, `RequestDeviceCall`,
`CreateComputePipelineAsyncCall`, `CreateRenderPipelineAsyncCall`,
`GetCompilationInfoCall`, `PopErrorScopeCall`, `CreateObject`, `ResolveObject`,
`AdapterCreated`, `DeviceCreated`, `BufferUnmapCall`, `BufferDestroyCall`,
`TextureDestroyCall`, `QuerySetDestroyCall`, `DeviceDestroyCall`,
`PushErrorScopeCall`, `QueueSubmitCall`, `QueueWriteBufferCall`,
`QueueWriteTextureCall`, `Settle` with its resolved/rejected outcome,
`UncapturedError` and `DeviceLostResolved`). `CreateObject` carries the
`mappedAtCreation` flag before the timeline argument. Graphics traces
device-timeline calls (`Create`,
`Finish`, `Submit`, `WriteBuffer`, `WriteTexture`, `MapAsyncDevice`,
`UnmapDevice`, `RequestAdapterDevice`, `RequestDeviceDevice`,
`OnSubmittedWorkDoneDevice`, `GetCompilationInfoDevice`, `MapAsyncEarlyReject`,
`DestroyObject`, `LoseDevice`, `DeviceLostResolved`,
`PushErrorScope`, `PopErrorScope`, and `DispatchError` for wgpu backend
errors drained outside a modeled operation), device-timeline
asynchronous continuations
(`AdapterReady`, `DeviceReady`, `PipelineComplete`, `CompilationInfoComplete`),
queue-timeline steps (`QueueSubmitSteps`, `QueueWriteBufferSteps`,
`QueueWriteTextureSteps`, `QueueUnmapWriteSteps`, emitted immediately after
the wgpu call that enqueues the work as an assumed execution point),
wait completions (`MapComplete`, `WorkDoneComplete`), loss
completions (`MapCompleteOnLoss`, `WorkDoneCompleteOnLoss`), and resource
usage scope validations (`UsageScopeEntry` and `UsageScopeResult`, emitted at
compute dispatch, render pass end and render bundle finish). `Submit` traces
the device timeline when graphics validates the command buffers;
`QueueSubmitSteps` traces the Queue timeline right after `queue.submit` calls
it for every command buffer of one script submit; `WriteBuffer`, `WriteTexture`,
and the write-back unmap are followed by their own queue-step events the same
way. Canvas presentation submits its own command buffer directly and its queue
steps are not traced. A map callback for a map cancelled by `unmap()` or
`destroy()` reports its failure to content but emits no trace event. Every
WebGPU trace event carries the client's content timeline id as its last
argument. The model comments map each action to the corresponding WebGPU
algorithm steps, and each property quotes the spec prose or step it checks.

`Finish` and `FinishRenderBundle` trace the objects named by the recorded
operations as dependencies. Content-side promise rejections that return
before reaching graphics are not traced, nor are graphics-side early
rejections that reply without a backend completion event (an invalid
`featureLevel`, a missing or consumed adapter, or a rejected `requestDevice`
required feature or limit); the promise call and its settlement are still
recorded. Encoder recording methods, `copyExternalImageToTexture`, canvas
presentation, a dedicated worker page, and a submit that writes to a mapped
buffer are not traced, so a validation error generated by a recording method
appears as an `Error` event without a traced call that caused it. Resource
usage scopes abstract texture subresources to the texture id and aspect, and
the standalone copy-command self-race validation is not modeled.
`ReleaseObjects` and `ReleaseClient` are not traced; the model keeps script
and backend objects resident for the client lifetime. The trace page runs only
in a window.

### Navigation scope

Creating a navigable takes two steps: the content process creates the
document, realm and environment settings object, and the user agent creates the
agent, browsing context, group membership and navigable record.  Which step
runs first is decided by which process started the flow.

- A content process that creates the document itself (an iframe, or
  `window.open` with an opener) sends `BrowsingContextCreationRequest`:
  `ContentCreateChildNavigable` (an iframe, with its parent navigable)
  or `ContentCreateTopLevelNavigable` (a new top-level traversable), then
  `UserAgentCompleteNavigableCreation`.
- The user agent that starts the flow (the initial traversable, an anchor
  target, `window.open` with noopener) creates the agent and sends
  `Command::CreateBrowsingContextDocument` to it: `UserAgentCreateNavigable`
  then `ContentCompleteNavigableCreation`.

`Navigate` is traced by the user agent's navigate algorithm and the
model gates it on the navigable's user-agent step.  For a content-initiated
creation that also means the content document step ran first.  For a
user-agent-initiated creation the navigable can be navigated while its
document's content-side command is still in flight: the user agent queues that
command before the navigation, so the document exists in the agent's content
process before any document the navigation creates, and the model records the
code's order rather than gating navigation on the document step.

Several navigations can be in flight at once.  A navigable's ongoing
navigation is a single navigation id that a newer navigation replaces
([`navigate`](https://html.spec.whatwg.org/#navigate) step 21), so an older
navigation still fetching or waiting for beforeunload finds its continuation
stale: `navigate` step 25.2 after the beforeunload check,
[`attempt to populate the history entry's document`](https://html.spec.whatwg.org/#populating-a-session-history-entry)
step 5.1 after the fetch, and the finalize path's stale-continuation guard.
Each of those traces `AbandonNavigation`; the model marks that navigation
aborted and leaves the newer navigation's ongoing id alone.  A navigation is
abandoned at most once, since the three checks run in sequence.
`verify-specs.sh` records concurrent navigations with
`verification/concurrent-navigation-trace-page.html`: two child navigables
navigate while each other's navigation is in flight, and a third navigates
twice in one task so the first navigation is abandoned by the second.

The destination document's agent is fixed while the user agent handles the
navigation response, which is one step
([`attempt to populate the history entry's document`](https://html.spec.whatwg.org/#attempt-to-populate-the-history-entry's-document))
and one action:

- `AttemptToPopulateTheHistoryEntrysDocument` runs
  [`obtain a browsing context to use for a navigation response`](https://html.spec.whatwg.org/#obtain-browsing-context-navigation)
  and the document-owning steps of
  [`initialise the document object`](https://html.spec.whatwg.org/#initialise-the-document-object).
  Step 9.2 keeps the navigable's browsing context and group; step 10's Window
  reuse keeps the active document's agent cluster and step 11.4 obtains a
  similar-origin window agent for the origin.  The traced placement events
  (`ObtainSimilarOriginWindowAgent`, `ReuseActiveWindow`) mark which branch ran.
- Step 10 of that algorithm is the browsing context group switch: a new group,
  a new agent cluster and a new top-level browsing context and document, with
  the navigable moving to the new group and the opener relationships that
  pointed at it dropped.  No trace exercises it, because `swapGroup` stays
  false until COOP is computed.

### Browsing context groups and agent clusters in the model

Each navigable carries its origin, site and agent cluster.  The model also
keeps each group's top-level browsing context set and site→cluster map, and
each cluster's site and group.  `UserAgentCreateNavigable` creates a group and
its first cluster (when the user agent starts the creation),
`UserAgentCompleteNavigableCreation` joins the creator's group and records the
cluster the origin resolved to there, and
`AttemptToPopulateTheHistoryEntrysDocument` puts a later document on a cluster
of the same group unless the response swaps the group.  The group changes only for a COOP
enforcement result, which the code does not compute yet.

Origins and sites are trace atoms.  Every opaque origin serializes as `null`,
so the producers trace `partition_key()` and `identity_key()` instead and the
model compares those strings.  A cluster is keyed by site (an origin-keyed
cluster needs an `Origin-Agent-Cluster` request, which the code does not
compute), so two same-site cross-origin documents share a cluster.
`DocumentsInAClusterShareSite` states that guarantee: documents sharing an agent
cluster share a site.  The spec makes them same origin only for an origin-keyed
cluster, and two same-origin documents can still be in different agents when
they are in different browsing context groups.

`DestroyChildNavigable` empties a destroyed group's top-level browsing context set
and keeps its site→cluster map, so the group is never reused.  The spec's agent
cluster map is a weak map whose entries disappear with their clusters; the
model keeps the map entries for the life of the run.

A sandboxed creation is not modeled.  `ContentCreateChildNavigable` and
`ContentCreateTopLevelNavigable` require the creation origin to be the
creator's, so an opaque-origin (sandboxed) child or popup — a new agent cluster
in its own process — has no base action, and a trace that records one fails
validation.  The verification pages create same-origin children only.

### Document load scope

`Navigation` models each document's load lifecycle from the moment the user
agent places a navigation response on a navigable to
`finalize a cross-document navigation`.  It models the asynchronous points,
not each step of the code:

| Action | Async point |
|---|---|
| `ParsingDone` | parsing stops and `the end` starts; a parse-time fetch may leave the load event delayed |
| `DomContentLoaded` | the task `the end` step 8 queues fires `DOMContentLoaded` |
| `NothingDelaysLoad` | the spins of steps 9 and 10 end: no script can run later and nothing delays the load event any more |
| `DocumentLoad` | the task step 11 queues fires `load`, after the `DOMContentLoaded` task it shares a queue with |

`DocumentLoad` requires `DomContentLoaded` and no load event delay, so the
model checks that `load` never precedes `DOMContentLoaded`;
`InteractiveDocumentCompletes` is the liveness property: a document that
stopped parsing and fired `DOMContentLoaded` eventually completes.

`AttemptToPopulateTheHistoryEntrysDocument` records the destination document
itself (it places the document on the navigable, in phase `parsing`).  The
model's `FinalizeCrossDocumentNavigation` requires the document to be
`complete`: the user agent finalizes after the content process reported the
load, which is the order the code runs.

### Actions and their spec algorithms

Each model action names the algorithm it runs and carries that algorithm's
anchor as a comment above its definition.

| Action | Spec algorithm |
|---|---|
| `ContentCreateChildNavigable` | `create a new child navigable` step 3, which runs the content half of `creating a new browsing context and document` |
| `ContentCreateTopLevelNavigable` | `creating a new auxiliary browsing context and document` step 4, which runs the content half of `creating a new browsing context and document` |
| `UserAgentCreateNavigable` | `creating a new browsing context group and document` |
| `UserAgentCompleteNavigableCreation` | `creating a new browsing context and document` steps 1, 9 and 23 in the user agent |
| `ContentCompleteNavigableCreation` | `creating a new browsing context and document` steps 10, 13, 15 and 22 in content |
| `AttemptToPopulateTheHistoryEntrysDocument` | `attempt to populate the history entry's document`: `obtain a browsing context to use for a navigation response` (step 9.2, or step 10's group switch) and `initialise the document object` steps 10 and 11.4 |
| `DestroyChildNavigable` | `destroy a child navigable` |
| `Navigate` | `navigate` step 7, which creates the navigation id |
| `SetOngoingNavigation` | `navigate` step 21 |
| `StepsToFireBeforeUnload` | `steps to fire beforeunload` |
| `CheckIfUnloadingIsCanceled` | `check if unloading is canceled`, with `navigate` step 25.2 continuing unless it aborts or a newer navigation replaced the ongoing navigation |
| `AbandonNavigation` | `navigate` step 25.2 and `attempt to populate the history entry's document` step 5.1, which abort a navigation whose navigable's ongoing navigation changed |

### IndexedDB scope

`IndexedDB.tla` models the Indexed Database parallel and event-loop algorithms.
TLC checks the transaction scheduling liveness property `LiveTransactionsStart`
over `LivenessSpec` with `IndexedDBLiveness.cfg`: a reduced action set
(open/upgrade, transaction lifecycle, parallel-queue and task dispatch, without
request or data branches) and minimal universes.  The `CanStart` constraints
allow overlapping read-only transactions to start together while a
read/write transaction waits for earlier overlapping transactions, and include
the SQLite single-writer rule, so a read/write transaction waits only for
another writer that has started; waiting for every unfinished writer would
deadlock two read/write transactions and make `LiveTransactionsStart` fail.
`CanDispatchRequest` orders request dispatch across overlapping transactions
in creation order, so read-only transactions still run concurrently while an
earlier transaction's unprocessed request dispatches first.  The recorded
events are replayed against the model by `IndexedDBTrace.tla`;
`verification/indexeddb-trace-page.html` opens database `d1`, creates object
store `s1` and adds one record during `upgradeneeded`, lets the upgrade
transaction commit, aborts a transaction, opens a database and runs a read/write
transaction followed by two empty read-only transactions (whose `complete`
events must stay in creation order), closes a connection during an upgrade
(which must fail the open request with `AbortError`), and runs two
`about:srcdoc` environments that open a shared database.  `IndexedDB.tla`'s
`DispatchExecuteRequest` requires `CanDispatchRequest(tx)` and
`WriteOutstandingChanges` requires `CanCommit(tx)`, so trace validation rejects
an event where a later overlapping transaction dispatches a request or commits
before an earlier live overlapping transaction on the same database has
finished its corresponding step, including read-only transactions;
disjoint-scope transactions start and complete independently.  Content records script calls and the task and
handler-return actions, recording each environment by its document id; net
records the parallel steps and message processing.  Script-call events,
task-dispatch events, handler-return events and net events are named after the
Indexed Database algorithm or model action they run; each method records a
trace event for the specific model action it performs (`AddToConnectionQueue`,
`CreateTransaction`, `FireVersionChangeEvent`, `ReturnFromSuccessHandler`, and
so on) rather than a generic queue processing or task-dispatch event.  The
transaction request list lives on the parallel side, while script keeps a
mirror count: `AsynchronouslyExecuteRequest` adds a request, a success or error
event return removes one, and when the mirror reaches zero the script state
enters `committing` (commit a transaction step 1), as it also does when cleanup
or an upgradeneeded return deactivates a transaction with no requests.  Content
sends `TransactionInactive` or `request_event_finished` when an event finishes
or cleanup deactivates a transaction, net removes the request from its list,
and net starts `AutomaticallyCommitATransaction` once that list is empty.
`CommitIsSent` accepts either an explicit commit message or this automatic
transition when the script mirror is empty and its notification is in flight
or the parallel side is ready to auto-commit.  The manager
dispatches a request's operation to the database worker through
`DispatchExecuteRequest`, which records the request as in flight once it is at
the head of the transaction's unprocessed request list, and `ExecuteRequest`
runs when the worker returns.  In the base model each request is processed once
and schema changes per upgrade transaction are capped (`MaxSchemaChanges`), so
repeated cursor re-execution is left to the trace consumer's recording.
`CleanupATransaction` models the script-side cleanup around control returning
to the event loop.  For a task that finalizes script state without firing an
event (the abort finalize task and a skipped versionchange event),
`AbortTransactionSteps` or `FireVersionChangeEvent` is traced without a return
action, matching the model's `NoDispatch` actions.  `OpenADatabaseConnection`
and `DeleteADatabase` collect the versionchange targets and queue their tasks in
the same action: the continuation has no asynchronous boundary between them, so
a separate action would allow interleavings the code cannot produce.  The
content process's shared counter gives each factory's open requests, requests,
promises and transactions distinct ids, and an upgrade transaction reuses its
open request's id (which is also its connection id).  Every id in the recorded
args is prefixed with the owning factory's UUID so ids from different content
processes do not collide; the trace consumer then renumbers each kind's code
ids into the model's id universes in trace order and passes `tx_alias`, the set
of `<<code id, model id>>` pairs populated when the model's
`UpgradeADatabase` or `IDBDatabaseTransaction` action creates a transaction.
Content sends `TransactionCommitted` when step 2.5.2 sets a transaction's state
to finished and before firing its `complete` event, so net records the commit
and runs `WaitForUpgradeTransactionToFinish` before a `complete` handler's new
transaction can reach the parallel side.  The trace consumer also accepts the
`IDBFactoryDatabases`, `IDBDatabaseClose`, `IDBObjectStoreDeleteIndex`,
`IDBTransactionAbort`, `AsynchronouslyExecuteRequestAgain`,
`FinishDeletingADatabase`, `ForceCloseADatabaseConnection` and
`CloseADatabaseConnection` actions, and TLC checks the base model's invariants
from `IndexedDBTrace.cfg` at every replay step.  Opaque `file:` origins are
given their own storage key so the `file:` verification page and its srcdoc
children can use IndexedDB.

### MessagePort scope

The trace consumer replays the recorded events against `MessagePort.tla`,
which maps one-to-one to the HTML spec's channel messaging steps
(`NewMessageChannel` = entangle, `PostMessage` = step 7 of the message port
post message steps, `ReceiveMessage` = the message task firing,
`Transfer`/`TransferReceive` = the transfer steps).  The fine-grained routing
queue and per-event-loop task queues of `MessagePortExtraFG.tla` (the
refinement model; `MessagePortFG.tla` is the finite-state variant) are an
implementation detail: the abstract `MessagePort` model's per-port queue
preserves the FIFO ordering the message tasks must respect, and the
`ReceiveMessage` trace carries the popped message id so the consumer checks
the pop against the queue head.

`verification/messageport-trace.html` drives the actions in the
verification session: it creates channels, delivers messages directly, runs
the multi-transfer ordering flow of
`Channel_postMessage_with_transfer_incoming_messages.any.js` (messages
posted at each transfer step are received in post order), and delivers
through a transferred port.  The content processes trace
`NewChannel`/`PostMessage`/`ReceiveMessage`/`Transfer`/`TransferReceive`,
the user agent traces `RouteMessage`, and `RunTask` (the physical task
handling) is traced by the content processes; the coarse consumer skips the
latter two event kinds.

### RenderingOpportunity scope

The model tracks the frame-production cycle per **top-level traversable** and
its **child frames** (iframes). `RenderingOpportunity` and the composition
actions (`GraphicsComputed`, `Deadline`, `OutOfBandComputed`) only ever fire for
top-levels (the embedder sends `frame_needed` for webviews; the graphics process
traces the composition action its kind names before it sends the frame), while
`NoteUiStateUpdate`/`UpdateTheRendering` are traced for every frame. The
pipeline itself is documented in `user_agent/README.md` ("Rendering pipeline");
this section covers what the trace model records.

Frames are created dynamically by the `CreateFrame` action: the initial
top-level traversable (parent `NoParent`) and iframes (parent is an existing frame)
can be born at any time. The browsable context creation paths' graphics-relevant
part is therefore traced for this spec too as `CreateFrame`, so the model's
frame set grows from the trace alone.
The verification session (`verify-specs.sh`) navigates through
`verification/iframe-trace-page.html`, which embeds a cross-site `file://`
iframe containing a leaf iframe, so the child rendering path and the removal of
a subtree are actually traced and validated; its `deadline-trace-page.html` and
`outofband-trace-page.html` record the deadline and out-of-band composition
kinds, and `animating-trace-page.html` keeps an animation frame callback
pending so every composed frame notes the next cycle (the only way animated
content reaches the model).

A render cycle is numbered: the user agent stamps the number on the updates it
queues, content carries it on the frames it paints, and graphics drops a frame
whose cycle a newer one superseded (`FrameDropped`). Only a composition that
presents the top-level content frame advances the number. A cycle whose update
stays outstanding past the user agent's timeout is a missed frame: the user
agent stops waiting for it, drops the cycle and starts the next one
(`MissedFrame`), so the abandoned cycle's late frames are dropped instead of
composing. A stored frame is accounted for once (`FrameStored`), then consumed
by a composition (`GraphicsComputed`) or dropped instead of stored
(`FrameDropped`), which is what keeps the pipeline bounded. `FrameStored` and
`FrameDropped` carry the stored frame's own navigable id even though graphics
composes a child frame in its root's compositor: a child's store or drop is a
child render's outcome, not the top-level's. A child frame painted by its
parent's update has no render of its own in the model, so its store or drop
stutters when no child render is pending.

The model keeps its state space finite with a cap (`CommandDepth`) on the
updates content was sent and has not run, and a `Done` action that stutters
once every cap is hit: the real pipeline has no such cap, so a trace that
overflows it fails validation. The base-model configuration caps the frame
universe at one top-level and one child (`RenderingOpportunity.cfg`) to keep
the invariant and liveness check fast; the trace validation uses every frame
id the trace references and a larger `TraceCommandDepth`, because a document
that blocks its event loop while out-of-band layers keep arming cycles builds
a deeper backlog than the base model's cap.  A page with more concurrent child
navigables deepens that backlog again: when a trace overflows the bound, raise
`TraceCommandDepth` in `render_rendering_opportunity_trace_module` — the bound
is a replay cap, not a property of the pipeline.

### RenderingOpportunity remaining work

The model's counters are relative to the last paint: a paint rebases them by
the compositions it consumed (the embedder presents what was composed), which
is what keeps them within `CommandDepth` across a long trace.

What graphics composes out of band depends on environment state the model does
not carry: `Deadline` needs a changed out-of-band layer (a video frame or a
worker's canvas commit) and `OutOfBandComputed` needs one to present.  The
model's cycle flag is arm-and-clear: `RenderStarted` arms it and `FrameStored`
or a composition clears it.  Neither `Deadline` nor `OutOfBandComputed` carries
a state guard: graphics decides the composition when its trigger arrives (a
deadline expiring, a `ComposeOutOfBand` command with no deadline armed) and
delivers it once the GPU finishes, which can be after the trigger's state
changed — a deadline composition can follow the update it was decided for, and
an out-of-band composition decided before `RenderStarted` can be traced after
it.  The trace carries only the delivery.

The recorded session's pages do not miss a frame, so `MissedFrame` is only
checked by the base model. A miss needs a cycle's wait to stay unserved for the
user agent's timeout with a paint after it, and the session's pages either
finish in time or have a dirty out-of-band layer: the deadline composition ends
the wait and starts the next one, so an out-of-band-animated page keeps the
pipeline alive while its content event loop is blocked and never misses.

The session has no dedicated `FrameDropped` coverage. A page whose worker-driven
offscreen canvas keeps arming cycles while the document blocks its event loop
records drops, but its trace does not replay: content falls far enough behind
that the model's counter abstraction stops matching. The counters are relative
to the last paint (`composed` is rebased at each one) while content's backlog is
a task queue that a paint does not shrink, so a deep backlog makes the model
run out of `queued` commands that content still owes (`UpdateTheRendering` with
nothing left to render). Closing that needs the model to carry the backlog
without the paint rebase, or a content-side bound on queued commands.

The base model passes its invariants (`TypeOK`, `QueuedLeadsRendering`,
`RenderingLeadsComposed`, `DoubleBufferBound`, `PendingUpdateLeadsComposition`)
and the `UiStateUpdatesServiced` liveness property.

A capture occasionally fails `GraphicsComputed`'s guard
(`rendering_updated > composed`): one `GraphicsComputed` arriving after the
update it belongs to was already composed.  It failed once in six consecutive
captures of the same pages, with the failing entry among a run of
`NoteUiStateUpdate`s at startup, and passed all other runs; the cause was not
investigated.  `UiStateUpdatesServiced` and the counters are the model's, so a
second composition for one update has no state to match.

The model abstracts all UI state update notes into `NoteUiStateUpdate` and
relies on `RenderingOpportunity` fairness to eventually service a batched
update, so it does not distinguish a cross-origin content change arriving out
of band (the graphics-side `CompositionChanged` that notes a non-top-level
frame) from any other note. The model batches the whole hierarchy, while the UA
drains each navigable independently (see `user_agent/README.md`, "Rendering
pipeline"). Expressing that recovery in the model would need a distinct
`CompositionChanged`-style note event and a `request_next_frame` recovery
action, and is deferred.

### FileSystem scope

`FileSystem.tla` models the script objects on the content side and the parallel
state on net, joined by per-storage-key `fileSystemQueues` and per-environment
task queues.  `StartFileSystemOperation` marks a key's queue head as started
without removing it; the manager thread runs the state-machine transitions and
dispatches only actual file I/O to the worker pool.  The completion action for
that head removes it and clears `activeOperations[key]`, so each key runs one
operation at a time while different keys can be in flight together.
Each realm (window or dedicated worker) has its own file system environment id,
which every `FileSystem` trace event carries as its first argument; the trace
consumer's `TraceEnvironments` is the set of ids in the trace and
`TraceWorkers` comes from the sync-access-handle script events.  Entry ids are
a persisted counter, and stream, access-handle, iterator and promise ids are a
UUID scope plus a local counter; the trace data renderer renumbers the distinct
code ids to the model's 1-based id spaces in event order.  File handles are
found by environment and name, and `File` script objects by environment, entry
and version.

Content traces script calls before sending their request to net (the script
actions), traces `RunTask` when a `FileSystemTask` runs on the window or worker
event loop, `ResumeWorker` after a synchronous reply returns, and `Unload`
when a document or worker tears down before sending `ReleaseEnvironment`.  Net
traces `StartFileSystemOperation` when a storage key's queue head starts, each
queue step when the head completes (on the manager thread for operations with
no disk work, after the worker returns for disk work), one `ReadChunk` per
streamed chunk and one
for the loop close before sending its task, `CancelStream` when an active read
is cancelled, and `ReleaseEnvironment` when the environment release marker
runs.  `ReadChunk` carries the referenced entry's lock state, and the trace
wrapper checks that state against the model before running the action, so a
read without the model's shared lock fails validation.  Each net event
carries the storage key as its last argument; the trace renderer maps storage
keys to the model's `StorageKeys` and environments to their keys so script
actions enqueue onto the environment's key queue.  A get-stream read takes a shared lock on its file entry for
the duration of the read; the model's `LocksMatchHolders` counts that lock.  Net's `GetDirectorySteps`/`GetFileHandleSteps`/
`CreateWritableSteps`/`CreateSyncAccessHandleSteps` events carry the code id
the request created so the renderer can renumber later references.

The model omits subdirectories, directory iteration, `resolve()`,
`isSameEntry()`, `getDirectoryHandle()`, `seek` and `truncate`, so those
operations produce no `FileSystem` trace events and the verification page
uses only modeled operations.  The model's file data is a sequence of abstract
chunks (one per write), while code reads bounded byte chunks; the verification
page writes a single chunk to each file it streams, so the model's `ReadChunk`
chunk count matches.  `verification/filesystem-trace-page.html` drives the
window workflow (getDirectory, getFileHandle, createWritable with buffer and
File chunks, close, rejected write, abort, getFile, get stream, removeEntry),
a child frame on its own file URL with a second storage key, and a data-URL
dedicated worker that creates a sync access handle and runs write, read and
close.

### Indexed Database file copies

`IndexedDB.tla` models the copy pairing on a request record's `copyState`:
`CopyRequested` records a copy-backed execute request arriving, and
`CopyBytesDelivered` records the copied record result arriving from the file
system queue.  Whichever arrives first waits for the other: `waiting` when the
execute request arrived first, `parked` when the bytes arrived first, `ready`
once both are present.  `CopyRequested` moves a parked request to `ready` and a
request with no copy to `waiting`; `CopyBytesDelivered` moves a waiting request
to `ready` and parks bytes for a request that has not arrived;
`DispatchExecuteRequest` does not dispatch a request whose copy state is still
`waiting` or `parked`.  `CopyPairingWellFormed` requires a waiting or parked
request not to be processed and no in-flight transaction head to be waiting or
parked.  Net emits `CopyRequested` when the Indexed Database manager processes a
copy-backed execute request and `CopyBytesDelivered` when the file system
manager's copy completion arrives.  `verification/filesystem-copy-trace-page.html`
creates a file, stores a plain record, then stores a large plain record followed
in the same task by a record containing the file and a file system request, so
the trace records a copy-backed request and its copy result.  The later request
creates `after.txt`, so the copy's version check succeeds.  The file system side
of the copy is not modelled separately: the copy runs on the existing file
system queue, and the version check that turns a changed or removed
`FileReference` into `NotReadableError` is outside the model.

### Adding a spec

1. Write `{Name}.tla` (the model) and `{Name}Trace.tla` (the trace consumer) plus `{Name}.cfg` / `{Name}Trace.cfg` in `verification/tla_specs/`. Discovery is automatic from the flat `.tla` files.
2. Emit events from code with `verification::tla_log!(tracer, -> "{Name}", "Event", args...)`; content realms use the spec-parameterized `content/src/js/platform_objects.rs` helpers (`log_tla_event`, `log_tla_event_with_environment`). Trace helpers stay general across specs — pass the spec and event at the call site instead of adding a per-spec or per-event wrapper. Producers holding a `TraceSender`/`TLATracer` are the UA, content processes, the graphics process, and the embedder apps. A producer that owns the state a composition decides traces it before sending the message that reports it: a stamp taken after the send can land behind the receiver's own events on the shared clock.
3. For specs whose event args need TLA+ numeric types (e.g. generation counters), extend `collect_trace_ids_for_spec` / `render_trace_data_module_for_spec` in `verification/src/validate.rs` with a custom event renderer (see `render_gpu_rendering_trace_event`, which renders generation/region args as integer literals).
4. `./verification/verify-specs.sh` picks the new spec up automatically; a `CHECK {Name} ... OK` line means the recorded trace is consistent with the model.

### Spec file style

- **Deadlock checking stays on.** Never set `CHECK_DEADLOCK FALSE`. A capped
  model whose terminal state has no enabled action adds a `Done` stutter
  action guarded by its completed condition (`trace_index > TraceLength`, or
  `trace_index > Len(Trace)` for a trace consumer without a generated length)
  and leaves TLC's deadlock check at its default. A state with no successor
  then means the model or the code under validation is stuck, while the capped
  terminal state is a valid successor.
- The spec anchor URLs and `Step N:` comments in the `.tla` files are checked
  by the web-standards skill's `spec.mjs verify`: a quoted phrase is matched as
  a fragment of the rendered step, and a step comment that names another
  algorithm uses `Step N of <url#anchor>:`.  See
  `.agents/skills/web-standards/SKILL.md` for the verify command.
- The `.tla` model files carry **no prose**: at most a one-line comment stating the
  reason the spec exists. The model's definitions, action names, and invariants
  are the documentation — explanatory paragraphs about the modeled system live in
  this README and the owning feature's README, not in the spec.
- **Every base model is a capped instance, one config per spec.**  Keep every
  constant universe at **two or more ids** — a one-id universe hides the
  ordering and aliasing the model exists to check — and cap the graph by
  removing re-entrancy instead of shrinking a universe: `Navigation.cfg`
  gives a navigable one navigation (`MaxNavigationsPerNavigable`) and retires
  a destroyed navigable's id, so creation and destruction cannot repeat.  The
  trace consumer's config takes its universes from the recording and allows
  the navigations the recording contains.  Unbounded input is the trace
  consumer's job.

- **A liveness check gets its own reduced action set and config.**  TLC
  explores a temporal property over the entire reachable state graph, so
  attaching a liveness check to the full safety model (all actions and constant
  universes) makes TLC run for minutes over hundreds of thousands of states
  even after shrinking the constants.  Keep the full `Next`/`Spec` definitions,
  and give a liveness or safety config its own `*Next`/`*Spec` (for example
  `LivenessNext`/`LivenessSpec` in `IndexedDB.tla`, or `SafetyNext`/`SafetySpec`
  and `LivenessNext`/`LivenessSpec` in `WebGPU.tla`) whose actions include only
  those required to check that config's properties, with a separate config.
  Universes
  the property does not distinguish (one environment, storage key and database
  for a per-transaction liveness property) may be collapsed in the liveness
  config, and the state count must stay small enough to finish in seconds;
  re-run the liveness config when adding an action to its reduced next relation.

### TLA+/TLC gotchas (all confirmed with the bundled tla2tools.jar)

- TLC evaluates a module's **`Symmetry`** operator when another module
  instantiates it (`Base == INSTANCE Navigation`), even if the config does not
  select it.  `Permutations` over the trace model's atom sets — one atom per id,
  site and origin in the recording — is then enumerated before the first step
  and trace validation appears to hang (nine site atoms is already hundreds of
  thousands of sequences).  A model that a trace consumer instantiates therefore
  carries no `Symmetry` operator; the capped base model stays small without it
  (183k distinct states).

- The macOS `/usr/bin/java` stub may fail to locate an installed JVM (e.g. under a
  restrictive sandbox). The verifier resolves `$JAVA_HOME/bin/java` when `JAVA_HOME`
  is set, so point it at a JDK home (e.g. `/Library/Java/JavaVirtualMachines/temurin-21.jdk/Contents/Home`)
  instead of relying on launch-services discovery.

- The TLC **config parser** accepts only simple constant values: numbers,
  identifiers, strings, and sets. It rejects function-constructor `|->` syntax,
  tuples `<<>>`, and a trailing `====` line. To give the model a function-valued
  configuration (e.g. a hierarchy), make the universe a plain set constant and
  derive the function as an operator in the module, or make it a variable that
  the actions grow.
- TLC's `EXCEPT` does **not** add new domain elements: `[f EXCEPT ![x] = v]`
  with `x \notin DOMAIN f` warns and leaves `f` unchanged. When an action grows
  a function's domain, rebuild the function explicitly over the new domain
  (e.g. `[g \in live' |-> IF g = f THEN ... ELSE f[g]]`).
- TLC cannot quantify **temporal formulas** over a variable set
  (`\A f \in live: WF_vars(...)` fails at parse/evaluation time). Quantify over
  a constant universe with a live guard, and keep the per-frame state total
  over that universe (default values for not-yet-created elements) — applying
  a function outside its domain is a hard TLC error, not a disabled action.
- TLC2 resolves operator definitions in order of appearance — no forward
  references (relevant when generating trace-data modules: define the
  referenced operators before the operators that use them).
- Every action must list every variable it does not assign in `UNCHANGED`,
  including ones it only reads; TLC errors on a successor state it cannot
  fully specify.
- The `f \in live` guard also protects the trace consumer: a trace event
  referencing a frame that was never created fails the validation at that
  entry (deadlock at that state) instead of crashing TLC.

### Model fidelity lessons

These hold for every action added to a trace model:

- **A variable no event can set is a hole in the model.** An `animating` flag
  that no trace event sets lets animated pages diverge from the model in a way
  that only surfaces as a rejected trace. The animation state is carried by the
  `NoteUiStateUpdate` events an animating composition queues for the next cycle.
- **Clear state where the code clears it.** Graphics satisfies the render
  cycle's deadline when the top-level frame is *stored* (`FrameStored`), not
  when content runs the update: a deadline composition between those two points
  is real, and the model rejected it while it treated `UpdateTheRendering` as
  the end of the wait.
- **A composition can be delivered later than it was decided.** Graphics marks
  a deadline composition when the deadline expires — and an out-of-band
  composition when `ComposeOutOfBand` arrives with no deadline armed — and
  delivers it once the GPU finishes, so `Deadline` and `OutOfBandComputed`
  carry no state guard; their effects are gated the way the user agent gates
  them (an update a composition released is what leaves batched notes to
  service).
- **Follow the code's order when a navigable is destroyed.** The user agent
  removes the traversable it was told about and destroys the document (and its
  descendants) from there, so `DestroyChildNavigable` removes the subtree and the
  descendants' own removal events are consumed as already applied.
- **A trace that overflows a model bound is the bound's problem if the code is
  right.** `TraceCommandDepth` is a replay bound, not a property of the
  pipeline: it has to exceed the deepest backlog the recorded pages reach.
- **Trace a frame under its own navigable id.** Graphics composes child frames
  in the root's compositor, but a child's frame is stored and dropped under the
  child's navigable; logging both under the remapped root attributes a child
  frame's outcome to the top-level's render count. A composition consumes only
  stored frames, so a store or drop the model had not seen stays separate from
  the parent's composition.