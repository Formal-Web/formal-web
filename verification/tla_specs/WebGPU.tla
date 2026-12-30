------------------------------- MODULE WebGPU -------------------------------
(***************************************************************************)
(* The WebGPU device-timeline state asserted by formal-web: object       *)
(* invalidity, resource lifecycle state, command-buffer submission,      *)
(* error scopes, and promise ordering.                                    *)
(*                                                                         *)
(* Each definition links to the spec algorithm it models. "Step N" is the *)
(* numbering of that algorithm's list, nested steps as N.M. Quoted words  *)
(* are fragments of the steps. "Discrepancy:" marks a place where the     *)
(* model departs from the spec, with the reason.                          *)
(*                                                                         *)
(* STRUCTURE                                                               *)
(* Content handles the content-timeline steps and mirrors a few object    *)
(* states for script-visible results. The graphics WebGPU backend owns    *)
(* the device timeline: its object table records owners, object kinds,    *)
(* invalidity, used resources, buffer/mapping state, texture/query-set   *)
(* destruction, command buffers, error scopes, and device loss. Trace     *)
(* events are ordered by the shared monitor, so each action below is a    *)
(* device-timeline event or a content-timeline promise call recorded in   *)
(* that order.                                                             *)
(*                                                                         *)
(* ABSTRACTIONS                                                            *)
(* Object descriptor validation, limits, features, shader compilation and *)
(* actual queue execution are left out; an `errored` outcome means the   *)
(* device timeline generated a validation error for that call. An object  *)
(* created with `errored` or from an invalid/foreign object is invalid.   *)
(* Command-buffer `[[used_bind_groups]]` are flattened to the buffers,    *)
(* textures and query sets they use when the Finish event is traced.     *)
(* Buffer internal state is tracked as available (the default for a       *)
(* created buffer), unavailable (mapping started), or destroyed.          *)
(* Texture and query-set state is tracked as live or destroyed.           *)
(* Error message text is abstracted to the GPUError kind.                 *)
(* Async completions we receive from wgpu (adapter/device futures,         *)
(* compilation info, pipeline creation, map completion, submitted-work    *)
(* completion, error-scope reply) are separate actions from promise calls *)
(* and settlements, so a promise cannot settle before its backend event    *)
(* except where the spec rejects it before a backend event or the map is   *)
(* cancelled by unmap().                                                   *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS Promises, Devices, Objects

VARIABLES
    calls, settles,
    owners, kinds, invalid, lost, dependencies, unavailable, destroyed,
    commandBuffers,
    errorScopes, uncapturedPending, completedRequests,
    acceptedInvalid, acceptedDuplicate, acceptedUnusable, acceptedQueueState,
    stateViolations, scopeViolations, lostViolations

promiseVars == <<calls, settles>>
objectVars == <<owners, kinds, invalid, lost, dependencies, unavailable,
                destroyed, commandBuffers>>
scopeVars == <<errorScopes, uncapturedPending>>
requestVars == <<completedRequests>>
violationVars == <<acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                  acceptedQueueState, stateViolations, scopeViolations,
                  lostViolations>>
vars == <<promiseVars, objectVars, scopeVars, requestVars, violationVars>>

Range(s) == {s[i] : i \in 1..Len(s)}
Called == {calls[i].promise : i \in 1..Len(calls)}
Settled == Range(settles)
Position(p) == CHOOSE i \in 1..Len(settles) : settles[i] = p

IsUnique(s) ==
    \A i, j \in 1..Len(s) : i < j => s[i] # s[j]

ValueOf(rel, key, defaultValue) ==
    LET matches == {pair \in rel : pair[1] = key}
    IN IF matches = {} THEN defaultValue
       ELSE LET pair == CHOOSE p \in matches : TRUE IN pair[2]

ReplaceValue(rel, key, value) ==
    (rel \ {pair \in rel : pair[1] = key}) \cup {<<key, value>>}

Owned(o) == \E pair \in owners : pair[1] = o
OwnerMatches(d, o) == \E pair \in owners : pair[1] = o /\ pair[2] = d

KindOf(o) == ValueOf(kinds, o, "none")
StackOf(d) == ValueOf(errorScopes, d, <<>>)
PendingOf(d) == ValueOf(uncapturedPending, d, <<>>)

CallKind(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].kind

CallDevice(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].device

Tainted(d, deps) ==
    \E o \in deps :
        \/ o \in invalid
        \/ ~OwnerMatches(d, o)

BufferStateOk(d, b) ==
    /\ OwnerMatches(d, b)
    /\ KindOf(b) = "buffer"
    /\ b \notin destroyed
    /\ b \notin unavailable

TextureStateOk(d, t) ==
    /\ OwnerMatches(d, t)
    /\ KindOf(t) = "texture"
    /\ t \notin destroyed

ResourceStateOk(d, r) ==
    IF KindOf(r) = "buffer" THEN BufferStateOk(d, r)
    ELSE IF KindOf(r) = "texture" THEN TextureStateOk(d, r)
    ELSE IF KindOf(r) = "querySet" THEN
        /\ OwnerMatches(d, r)
        /\ r \notin destroyed
    ELSE OwnerMatches(d, r)

SubmitUnavailable(d, cbs) ==
    \E cb \in Range(cbs), pair \in dependencies :
        /\ pair[1] = cb
        /\ ~ResourceStateOk(d, pair[2])

Init ==
    /\ calls = <<>> /\ settles = <<>>
    /\ owners = {} /\ kinds = {} /\ invalid = {} /\ lost = {}
    /\ dependencies = {} /\ unavailable = {} /\ destroyed = {}
    /\ commandBuffers = {}
    /\ errorScopes = {} /\ uncapturedPending = {}
    /\ completedRequests = {}
    /\ acceptedInvalid = {} /\ acceptedDuplicate = {}
    /\ acceptedUnusable = {} /\ acceptedQueueState = {}
    /\ stateViolations = {} /\ scopeViolations = {} /\ lostViolations = {}

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#promise-ordering>

Call(kind, p, d) ==
    /\ p \notin Called
    /\ calls' = Append(calls, [kind |-> kind, promise |-> p, device |-> d])
    /\ UNCHANGED <<settles, objectVars, scopeVars, violationVars, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 3: "Let p be a new Promise."
MapAsyncCall(p, d) == Call("map", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Step 2: "Let promise be a new promise."
OnSubmittedWorkDoneCall(p, d) == Call("workDone", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 2: "Let promise be a new promise."
RequestAdapterCall(p, d) == Call("requestAdapter", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 2: "Let promise be a new promise."
RequestDeviceCall(p, d) == Call("requestDevice", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* Step 2: "Let promise be a new promise."
CreateComputePipelineAsyncCall(p, d) == Call("computePipeline", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Step 2: "Let promise be a new promise."
CreateRenderPipelineAsyncCall(p, d) == Call("renderPipeline", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Step 2: "Let promise be a new promise."
GetCompilationInfoCall(p, d) == Call("compilationInfo", p, d)

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Step 2: "Let promise be a new promise."
PopErrorScopeCall(p, d) == Call("errorScope", p, d)

\* <https://www.w3.org/TR/webgpu/#promise-ordering>
Settle(p) ==
    /\ settles' = Append(settles, p)
    /\ UNCHANGED <<calls, objectVars, scopeVars, violationVars, requestVars>>

MustPrecede(i, j) ==
    /\ i < j
    /\ calls[i].device = calls[j].device
    /\ calls[j].kind = "workDone"
    /\ calls[i].kind \in {"map", "workDone"}

MaySettle(p) ==
    \E j \in 1..Len(calls) :
        /\ calls[j].promise = p
        /\ p \notin Settled
        /\ \A i \in 1..Len(calls) :
              MustPrecede(i, j) => calls[i].promise \in Settled

---------------------------------------------------------------------------
\* Async device/queue timeline completions received from wgpu.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 3: "Set adapter to either:"
\* Step 4: "Issue the resolution steps on contentTimeline."
AdapterReady(request, outcome) ==
    /\ request \in Called
    /\ CallKind(request) = "requestAdapter"
    /\ outcome \in {"adapter", "null"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 3.4: "Let device be the result of creating a new device from adapter with descriptor."
DeviceReady(request, device, outcome) ==
    /\ request \in Called
    /\ CallKind(request) = "requestDevice"
    /\ CallDevice(request) = device
    /\ outcome \in {"created", "operation-error"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Step 2: "Let event occur upon the (successful or unsuccessful) completion of"
\* Step 3: "Listen for timeline event event"
PipelineComplete(request, device, outcome) ==
    /\ request \in Called
    /\ CallKind(request) \in {"computePipeline", "renderPipeline"}
    /\ CallDevice(request) = device
    /\ outcome \in {"created", "validation-error", "internal-error", "lost"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 5: "When either of the following events occur"
\* The callback arrives after the queue timeline passes the map point. A
\* cancelled map may have settled when unmap() rejected its promise before
\* the callback arrived, so only mapped/failed require completion first. An
\* aborted map can arrive after unmap() returned the buffer to available or
\* after a new map already made it unavailable again, so it carries no state
\* guard beyond the buffer being owned.
MapComplete(request, device, buffer, outcome) ==
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ Owned(buffer)
    /\ device \notin lost
    /\ outcome \in {"mapped", "failed", "aborted"}
    /\ IF outcome = "mapped" THEN
           buffer \in unavailable /\ buffer \notin destroyed
       ELSE IF outcome = "failed" THEN
           buffer \notin unavailable /\ buffer \notin destroyed
       ELSE
           TRUE
    /\ request \notin completedRequests
    /\ (outcome = "aborted" \/ request \notin Settled)
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Step 1: "Let event occur upon the completion of"
\* Step 2: "Listen for timeline event event"
WorkDoneComplete(request, device) ==
    /\ request \in Called
    /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    /\ device \notin lost
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Step 1: "Let event occur upon the (successful or unsuccessful) completion of"
\* Step 2: "Listen for timeline event event"
CompilationInfoComplete(request, device) ==
    /\ request \in Called
    /\ CallKind(request) = "compilationInfo"
    /\ CallDevice(request) = device
    /\ device \notin lost
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ UNCHANGED <<promiseVars, objectVars, scopeVars, violationVars>>

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#invalidity>

\* A creation call adds the new object and its dependency edges. A failed
\* device-timeline creation error or a dependency on an invalid/foreign
\* object makes the object invalid (contagious invalidity).
Create(o, d, deps, errored, kind) ==
    /\ ~Owned(o)
    /\ owners' = owners \cup {<<o, d>>}
    /\ kinds' = ReplaceValue(kinds, o, kind)
    /\ dependencies' = dependencies \cup {<<o, r>> : r \in deps}
    /\ invalid' = IF errored \/ Tainted(d, deps) THEN invalid \cup {o} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(d, deps) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {o} ELSE acceptedInvalid
    /\ lostViolations' =
          IF d \in lost /\ errored THEN lostViolations \cup {o} ELSE lostViolations
    /\ UNCHANGED <<promiseVars, lost, unavailable, destroyed, commandBuffers,
                   errorScopes, uncapturedPending, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
\* Step 1: "Let validationSucceeded be true if all of the following requirements are met, and false otherwise."
\* Step 3.1: "Generate a validation error."
\* Step 3.2: "Return an invalidated GPUCommandBuffer."
\* Step 4: "Set commandBuffer.[[command_list]] to this.[[commands]]."
\* Step 5: "Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]]."
\* Discrepancy: dependencies flatten the used bind groups to the buffers,
\* textures and query sets they reference.
\* Note: finish checks encoder validity, not resource state; the used
\* resources are checked again against state at submit.
Finish(o, d, deps, errored, kind) ==
    /\ ~Owned(o)
    /\ owners' = owners \cup {<<o, d>>}
    /\ kinds' = ReplaceValue(kinds, o, kind)
    /\ commandBuffers' = commandBuffers \cup {o}
    /\ dependencies' = dependencies \cup {<<o, r>> : r \in deps}
    /\ invalid' =
          IF errored \/ Tainted(d, deps) \/ d \in lost
          THEN invalid \cup {o} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(d, deps) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {o} ELSE acceptedInvalid
    /\ lostViolations' =
          IF d \in lost /\ errored THEN lostViolations \cup {o} ELSE lostViolations
    /\ UNCHANGED <<promiseVars, lost, unavailable, destroyed, errorScopes,
                   uncapturedPending, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Step 1: "If any of the following requirements are unmet, generate a validation error, invalidate each GPUCommandBuffer in commandBuffers and return."
\* Step 1: "Every GPUCommandBuffer in commandBuffers must be unique."
\* Step 1: "commandBuffer must be valid to use with this"
\* Step 1: "For each bindGroup in commandBuffer.[[used_bind_groups]]:"
\* The availability bullets of Step 1 require a used GPUBuffer's
\* [[internal state]] to be "available" and used GPUTexture and GPUQuerySet
\* objects to have [[destroyed]] false.
\* Step 2.1: "Invalidate commandBuffer."
\* Note: queue-timeline execution (Step 3) is not modeled.
Submit(d, cbs, errored) ==
    LET cbSet == Range(cbs)
        unique == IsUnique(cbs)
        invalidTarget == \E cb \in cbSet : Tainted(d, {cb})
        unavailableUsed == SubmitUnavailable(d, cbs)
        isLost == d \in lost
    IN
    /\ acceptedInvalid' =
          IF invalidTarget /\ ~errored /\ ~isLost
          THEN acceptedInvalid \cup cbSet ELSE acceptedInvalid
    /\ acceptedDuplicate' =
          IF ~unique /\ ~errored /\ ~isLost
          THEN acceptedDuplicate \cup cbSet ELSE acceptedDuplicate
    /\ acceptedUnusable' =
          IF unavailableUsed /\ ~errored /\ ~isLost
          THEN acceptedUnusable \cup cbSet ELSE acceptedUnusable
    /\ lostViolations' =
          IF isLost /\ errored THEN lostViolations \cup {d} ELSE lostViolations
    /\ invalid' = IF isLost THEN invalid ELSE invalid \cup cbSet
    /\ UNCHANGED <<promiseVars, owners, kinds, lost, dependencies,
                   unavailable, destroyed, commandBuffers, errorScopes,
                   uncapturedPending, acceptedQueueState, stateViolations,
                   scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Step 1: "buffer is valid to use with this."
\* Step 1: "buffer.[[internal state]] is available."
WriteBuffer(d, b, errored) ==
    /\ acceptedInvalid' =
          IF Tainted(d, {b}) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {b} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~BufferStateOk(d, b) /\ ~errored /\ d \notin lost
          THEN acceptedQueueState \cup {b} ELSE acceptedQueueState
    /\ lostViolations' =
          IF d \in lost /\ errored THEN lostViolations \cup {d} ELSE lostViolations
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   unavailable, destroyed, commandBuffers, errorScopes,
                   uncapturedPending, acceptedDuplicate, acceptedUnusable,
                   stateViolations, scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Step 3: "destination.texture.[[destroyed]] is false."
WriteTexture(d, t, errored) ==
    /\ acceptedInvalid' =
          IF Tainted(d, {t}) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {t} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~TextureStateOk(d, t) /\ ~errored /\ d \notin lost
          THEN acceptedQueueState \cup {t} ELSE acceptedQueueState
    /\ lostViolations' =
          IF d \in lost /\ errored THEN lostViolations \cup {d} ELSE lostViolations
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   unavailable, destroyed, commandBuffers, errorScopes,
                   uncapturedPending, acceptedDuplicate, acceptedUnusable,
                   stateViolations, scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 3: "this must be valid"
\* Step 3: "this.[[internal state]] is available."
MapAsyncDevice(d, b, errored) ==
    /\ acceptedInvalid' =
          IF Tainted(d, {b}) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {b} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~BufferStateOk(d, b) /\ ~errored /\ d \notin lost
          THEN acceptedQueueState \cup {b} ELSE acceptedQueueState
    /\ lostViolations' =
          IF d \in lost /\ errored THEN lostViolations \cup {d} ELSE lostViolations
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   unavailable, destroyed, commandBuffers, errorScopes,
                   uncapturedPending, acceptedDuplicate, acceptedUnusable,
                   stateViolations, scopeViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
\* The device initialization steps set a mappedAtCreation buffer's internal
\* state to "unavailable" and any other buffer's to "available".
\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 4: "Set this.[[internal state]] to"
SetUnavailable(o) ==
    /\ KindOf(o) = "buffer"
    /\ Owned(o)
    /\ o \notin invalid
    /\ o \notin destroyed
    /\ o \notin unavailable
    /\ unavailable' = unavailable \cup {o}
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   destroyed, commandBuffers, errorScopes, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations,
                   lostViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Step 4: "Set this.[[internal state]] to"
SetAvailable(o) ==
    /\ KindOf(o) = "buffer"
    /\ o \in unavailable
    /\ o \notin destroyed
    /\ unavailable' = unavailable \ {o}
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   destroyed, commandBuffers, errorScopes, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations,
                   lostViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* Step 1: "Set this.[[internal state]] to"
\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* Step 1: "Set this.[[destroyed]] to true."
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Step 1: "Set this.[[destroyed]] to true."
DestroyObject(o) ==
    /\ Owned(o)
    /\ KindOf(o) \in {"buffer", "texture", "querySet"}
    /\ o \notin destroyed
    /\ destroyed' = destroyed \cup {o}
    /\ unavailable' = unavailable \ {o}
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   commandBuffers, errorScopes, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations,
                   lostViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#lose-the-device>
\* Step 1: "Invalidate device."
LoseDevice(d) ==
    /\ d \notin lost
    /\ lost' = lost \cup {d}
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, dependencies,
                   unavailable, destroyed, commandBuffers, errorScopes,
                   uncapturedPending, violationVars, requestVars>>

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
\* Step 1: "Let scope be a new GPU error scope."
\* Step 2: "Set scope.[[filter]] to filter."
\* Step 3: "Push scope onto this.[[errorScopeStack]]."
PushErrorScope(d, filter) ==
    /\ errorScopes' =
          ReplaceValue(errorScopes, d,
            Append(StackOf(d), [filter |-> filter, errors |-> {}]))
    /\ UNCHANGED <<promiseVars, objectVars, uncapturedPending, violationVars, requestVars>>

HasCurrentScope(stack, kind) ==
    \E i \in 1..Len(stack) : stack[i].filter = kind

AddErrorToScope(stack, kind) ==
    LET matching == {i \in 1..Len(stack) : stack[i].filter = kind}
    IN IF matching = {}
       THEN stack
       ELSE LET index == CHOOSE i \in matching : \A j \in matching : j <= i
            IN [stack EXCEPT ![index].errors = @ \cup {kind}]

RemoveLast(stack) ==
    IF Len(stack) <= 1 THEN <<>> ELSE SubSeq(stack, 1, Len(stack) - 1)

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Step 1: "Let scope be the current error scope for error and device."
\* Step 2: "If scope is not undefined:"
\* Step 2.1: "Append error to scope.[[errors]]."
DispatchError(d, kind, captured) ==
    LET stack == StackOf(d)
        current == HasCurrentScope(stack, kind)
        isLost == d \in lost
    IN
    /\ scopeViolations' =
          IF isLost THEN scopeViolations \cup {<<d, "error-on-lost">>}
          ELSE IF (captured = "captured") # current
          THEN scopeViolations \cup {<<d, "attribution">>}
          ELSE scopeViolations
    /\ lostViolations' =
          IF isLost THEN lostViolations \cup {d} ELSE lostViolations
    /\ errorScopes' =
          IF isLost THEN errorScopes
          ELSE ReplaceValue(errorScopes, d, AddErrorToScope(stack, kind))
    /\ uncapturedPending' =
          IF isLost \/ current THEN uncapturedPending
          ELSE ReplaceValue(uncapturedPending, d, Append(PendingOf(d), kind))
    /\ UNCHANGED <<promiseVars, owners, kinds, invalid, lost, dependencies,
                   unavailable, destroyed, commandBuffers,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, requestVars>>

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Step 1.1: "Fire a GPUUncapturedErrorEvent named"
UncapturedError(d, kind) ==
    LET pending == PendingOf(d)
    IN
    /\ pending # <<>>
    /\ pending[1] = kind
    /\ uncapturedPending' = ReplaceValue(uncapturedPending, d, Tail(pending))
    /\ UNCHANGED <<promiseVars, objectVars, errorScopes, violationVars, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Step 1: "If this is lost:"
\* Step 1.1.1: "Resolve promise with null."
\* Step 2: "this.[[errorScopeStack]].size must be > 0."
\* Step 2.1: "Reject promise with an OperationError."
\* Step 3: "Let scope be the result of popping an item off of this.[[errorScopeStack]]."
\* Step 4: "Let error be any one of the items in scope.[[errors]], or null if there are none."
\* Step 5: "At an unspecified point now or in the future,"
PopErrorScope(d, result, request) ==
    LET stack == StackOf(d)
        isLost == d \in lost
        top == IF Len(stack) > 0
               THEN stack[Len(stack)]
               ELSE [filter |-> "none", errors |-> {}]
        resultOk ==
          IF isLost THEN result = "null"
          ELSE IF Len(stack) = 0 THEN result = "operation-error"
          ELSE IF top.errors = {} THEN result = "null"
          ELSE result \in top.errors
    IN
    /\ request \in Called
    /\ CallKind(request) = "errorScope"
    /\ CallDevice(request) = d
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ scopeViolations' =
          IF resultOk THEN scopeViolations
          ELSE scopeViolations \cup {<<d, "pop">>}
    /\ errorScopes' =
          IF isLost \/ Len(stack) = 0 THEN errorScopes
          ELSE ReplaceValue(errorScopes, d, RemoveLast(stack))
    /\ UNCHANGED <<promiseVars, objectVars, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, lostViolations>>

---------------------------------------------------------------------------

Next ==
    \/ \E p \in Promises, d \in Devices :
          MapAsyncCall(p, d) \/ OnSubmittedWorkDoneCall(p, d)
          \/ RequestAdapterCall(p, d) \/ RequestDeviceCall(p, d)
          \/ CreateComputePipelineAsyncCall(p, d)
          \/ CreateRenderPipelineAsyncCall(p, d)
          \/ GetCompilationInfoCall(p, d) \/ PopErrorScopeCall(p, d)
    \/ \E p \in Promises : MaySettle(p) /\ Settle(p)
    \/ \E r \in Promises, outcome \in {"adapter", "null"} :
          AdapterReady(r, outcome)
    \/ \E r \in Promises, d \in Devices, outcome \in {"created", "operation-error"} :
          DeviceReady(r, d, outcome)
    \/ \E r \in Promises, d \in Devices,
         outcome \in {"created", "validation-error", "internal-error", "lost"} :
          PipelineComplete(r, d, outcome)
    \/ \E r \in Promises, d \in Devices, b \in Objects,
         outcome \in {"mapped", "failed", "aborted"} :
          MapComplete(r, d, b, outcome)
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices : CompilationInfoComplete(r, d)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects,
         errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ \E kind \in {"buffer", "texture", "querySet", "bindGroup",
                           "textureView", "other"} :
               Create(o, d, deps, errored, kind)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects,
         errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ Finish(o, d, deps, errored, "commandBuffer")
    \* Bound command-buffer lists to two: Seq(Objects) is infinite and TLC
    \* cannot enumerate a quantifier over it.
    \/ \E d \in Devices, n \in 0..2 :
         \E cbs \in [1..n -> Objects], errored \in BOOLEAN :
          /\ ((Tainted(d, Range(cbs)) \/ ~IsUnique(cbs)
               \/ SubmitUnavailable(d, cbs))
              /\ d \notin lost) => errored
          /\ errored => d \notin lost
          /\ Submit(d, cbs, errored)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ (Tainted(d, {b}) \/ ~BufferStateOk(d, b)) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ WriteBuffer(d, b, errored)
    \/ \E d \in Devices, t \in Objects, errored \in BOOLEAN :
          /\ (Tainted(d, {t}) \/ ~TextureStateOk(d, t)) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ WriteTexture(d, t, errored)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ (Tainted(d, {b}) \/ ~BufferStateOk(d, b)) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ MapAsyncDevice(d, b, errored)
    \/ \E d \in Devices : LoseDevice(d)
    \/ \E o \in Objects : SetUnavailable(o) \/ SetAvailable(o) \/ DestroyObject(o)
    \/ \E d \in Devices, filter \in {"validation", "out-of-memory", "internal"} :
          PushErrorScope(d, filter)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"} :
          /\ d \notin lost
          /\ LET stack == StackOf(d)
                 captured == IF HasCurrentScope(stack, kind)
                             THEN "captured" ELSE "uncaptured"
             IN DispatchError(d, kind, captured)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"} :
          UncapturedError(d, kind)
    \/ \E d \in Devices, r \in Promises :
          LET stack == StackOf(d)
              isLost == d \in lost
              top == IF Len(stack) > 0
                     THEN stack[Len(stack)]
                     ELSE [filter |-> "none", errors |-> {}]
              validResults ==
                IF isLost THEN {"null"}
                ELSE IF Len(stack) = 0 THEN {"operation-error"}
                ELSE IF top.errors = {} THEN {"null"}
                ELSE top.errors
          IN \E result \in validResults : PopErrorScope(d, result, r)

Spec ==
    /\ Init /\ [][Next]_vars
    /\ \A p \in Promises : WF_vars(MaySettle(p) /\ Settle(p))

---------------------------------------------------------------------------
\* Properties

SettledOnce ==
    /\ Settled \subseteq Called
    /\ \A i, j \in 1..Len(settles) : settles[i] = settles[j] => i = j

Ordered(kind) ==
    \A i, j \in 1..Len(calls) :
        /\ MustPrecede(i, j)
        /\ calls[i].kind = kind
        /\ calls[j].promise \in Settled
        => /\ calls[i].promise \in Settled
           /\ Position(calls[i].promise) < Position(calls[j].promise)

WorkDoneInCallOrder == Ordered("workDone")
EarlierMapsSettleBeforeWorkDone == Ordered("map")
InvalidityContagious == acceptedInvalid = {}
ResourceStateCheckedAtSubmit == acceptedUnusable = {}
ResourceStateCheckedAtUse == acceptedQueueState = {}
SubmitCommandBuffersUnique == acceptedDuplicate = {}
ErrorScopesFollowSpec == scopeViolations = {}
LostDeviceGeneratesNoError == lostViolations = {}

TypeOK ==
    /\ unavailable \cap destroyed = {}
    /\ \A o \in unavailable : Owned(o)
    /\ \A o \in destroyed : Owned(o)
    /\ \A o \in commandBuffers : Owned(o)
    /\ completedRequests \subseteq Called

InvalidStaysInvalid == [][invalid \subseteq invalid']_vars
DestroyedStaysDestroyed == [][destroyed \subseteq destroyed']_vars
PromisesSettle == \A p \in Promises : (p \in Called) ~> (p \in Settled)
=============================================================================
