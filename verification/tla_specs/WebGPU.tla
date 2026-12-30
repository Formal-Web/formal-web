------------------------------ MODULE WebGPU -------------------------------
(***************************************************************************)
(* A model of the WebGPU timelines and object lifecycle.                  *)
(*                                                                         *)
(* Each definition links to the spec algorithm it models. "Step N" is the *)
(* numbering of that algorithm's list, nested steps as N.M. Quoted words *)
(* are fragments of the steps. "Note:" marks a place where the model      *)
(* departs from the spec, with the reason.                                *)
(*                                                                         *)
(* STRUCTURE                                                               *)
(*                                                                         *)
(* Content timeline (script): GPUAdapter, GPUDevice, GPUQueue and the     *)
(* other script-visible WebGPU objects live in scriptObjects. Script      *)
(* calls are enabled by conditions on script objects alone and append a   *)
(* message to deviceTimelineQueue for the device timeline.                *)
(*                                                                         *)
(* Device timeline: consumes messages from deviceTimelineQueue, updates    *)
(* the internal objects in owners/kinds/invalid/lost/destroyed/unavailable *)
(* /dependencies, and calls into wgpu by appending a job to               *)
(* queueTimelineQueue.                                                     *)
(*                                                                         *)
(* Queue timeline (wgpu): the jobs deviceTimelineQueue's consumer hands    *)
(* to wgpu live in queueTimelineQueue. When wgpu answers, its completion  *)
(* enqueues the device-timeline steps in contentTimelineQueue (for steps  *)
(* issued back to content) or runs the device-timeline continuation       *)
(* directly, and the trace events record the resulting promise steps.     *)
(*                                                                         *)
(* Steps the spec issues to the content timeline from a device or queue   *)
(* operation append a message to contentTimelineQueue, which the content  *)
(* resolution actions (AdapterCreated, DeviceCreated, ResolveObject)      *)
(* consume in order.                                                       *)
(*                                                                         *)
(* Command-buffer validation captures resource state at submit, and       *)
(* buffer/texture/query-set state changes are separate device steps as in *)
(* the code. Descriptor validation, limits, features, shader compilation  *)
(* and GPU execution are abstracted; an `errored` outcome means the device *)
(* timeline generated a validation error.                                 *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS Promises, Devices, Objects, QueueBound

VARIABLES
    calls, settles,
    scriptObjects, scriptKinds, scriptDevices, scriptDeviceAdapter,
    deviceTimelineQueue, queueTimelineQueue, contentTimelineQueue,
    backendAdapters, adapterState,
    backendDevices, backendQueues, backendDeviceAdapter,
    owners, kinds, invalid, lost, dependencies, unavailable, destroyed,
    commandBuffers,
    errorScopes, uncapturedPending, completedRequests,
    lostResolved,
    acceptedInvalid, acceptedDuplicate, acceptedUnusable, acceptedQueueState,
    stateViolations, scopeViolations, lostViolations

promiseVars == <<calls, settles>>
scriptVars == <<scriptObjects, scriptKinds, scriptDevices, scriptDeviceAdapter>>
timelineVars == <<deviceTimelineQueue, queueTimelineQueue, contentTimelineQueue>>
adapterVars == <<backendAdapters, adapterState>>
deviceVars == <<backendDevices, backendQueues, backendDeviceAdapter>>
objectVars == <<owners, kinds, invalid, lost, dependencies, unavailable,
                destroyed, commandBuffers>>
scopeVars == <<errorScopes, uncapturedPending>>
requestVars == <<completedRequests>>
lifecycleVars == <<lostResolved>>
violationVars == <<acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                  acceptedQueueState, stateViolations, scopeViolations,
                  lostViolations>>
backendVars == <<adapterVars, deviceVars, objectVars>>
vars == <<promiseVars, scriptVars, timelineVars, backendVars, scopeVars,
          requestVars, lifecycleVars, violationVars>>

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

RemoveLast(stack) ==
    IF Len(stack) <= 1 THEN <<>> ELSE SubSeq(stack, 1, Len(stack) - 1)

Owned(o) == \E pair \in owners : pair[1] = o
OwnerMatches(d, o) == \E pair \in owners : pair[1] = o /\ pair[2] = d
KindOf(o) == ValueOf(kinds, o, "none")
StackOf(d) == ValueOf(errorScopes, d, <<>>)
PendingOf(d) == ValueOf(uncapturedPending, d, <<>>)
AdapterStateOf(a) == ValueOf(adapterState, a, "none")
BackendQueueDevice(q) == ValueOf(backendQueues, q, "none")
BackendDeviceAdapter(d) == ValueOf(backendDeviceAdapter, d, "none")
ScriptKind(o) == ValueOf(scriptKinds, o, "none")
ScriptDeviceOf(o) == ValueOf(scriptDevices, o, "none")
ScriptDeviceAdapter(d) == ValueOf(scriptDeviceAdapter, d, "none")

IsBackendDevice(d) == d \in backendDevices
IsBackendQueue(q) == \E pair \in backendQueues : pair[1] = q

CallKind(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].kind

CallDevice(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].device

CallAdapter(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].adapter

CallRecord(kind, promise, device, adapter, object) ==
    [kind |-> kind, promise |-> promise, device |-> device, adapter |-> adapter,
     object |-> object]

DeviceMsg(type, device, object, objectKind, request, adapter, queue, args) ==
    [type |-> type, device |-> device, object |-> object,
     objectKind |-> objectKind, request |-> request, adapter |-> adapter,
     queue |-> queue, args |-> args]

EmptyDeviceMsg == DeviceMsg("", "none", "none", "none", "none", "none", "none", <<>>)

ContentMsg(type, request, object, device, queue, objectKind) ==
    [type |-> type, request |-> request, object |-> object, device |-> device,
     queue |-> queue, objectKind |-> objectKind]

EmptyContentMsg == ContentMsg("", "none", "none", "none", "none", "none")

QueueJob(type, request, device, object, objectKind, adapter, queue) ==
    [type |-> type, request |-> request, device |-> device, object |-> object,
     objectKind |-> objectKind, adapter |-> adapter, queue |-> queue]

EmptyQueueJob == QueueJob("", "none", "none", "none", "none", "none", "none")

FindJob(queue, type, request) ==
    LET indices == {i \in 1..Len(queue) :
                        queue[i].type = type /\ queue[i].request = request}
    IN IF indices = {} THEN EmptyQueueJob
       ELSE queue[CHOOSE i \in indices : TRUE]

DropJob(queue, type, request) ==
    SelectSeq(queue, LAMBDA job : ~(job.type = type /\ job.request = request))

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
    /\ scriptObjects = {} /\ scriptKinds = {} /\ scriptDevices = {}
    /\ scriptDeviceAdapter = {}
    /\ deviceTimelineQueue = <<>> /\ queueTimelineQueue = <<>>
    /\ contentTimelineQueue = <<>>
    /\ backendAdapters = {} /\ adapterState = {}
    /\ backendDevices = {} /\ backendQueues = {} /\ backendDeviceAdapter = {}
    /\ owners = {} /\ kinds = {} /\ invalid = {} /\ lost = {}
    /\ dependencies = {} /\ unavailable = {} /\ destroyed = {}
    /\ commandBuffers = {}
    /\ errorScopes = {} /\ uncapturedPending = {}
    /\ completedRequests = {} /\ lostResolved = {}
    /\ acceptedInvalid = {} /\ acceptedDuplicate = {}
    /\ acceptedUnusable = {} /\ acceptedQueueState = {}
    /\ stateViolations = {} /\ scopeViolations = {} /\ lostViolations = {}

---------------------------------------------------------------------------
\* Content timeline: script calls and object creation.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 2: "Let promise be a new promise."
RequestAdapterCall(p, adapter) ==
    /\ p \notin Called
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("requestAdapter", p, "none", adapter, adapter))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("requestAdapter", "none", adapter, "adapter", p, adapter, "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 2: "Let promise be a new promise."
RequestDeviceCall(p, device, adapter) ==
    /\ p \notin Called
    /\ ScriptKind(adapter) = "adapter"
    /\ ScriptKind(device) = "none"
    /\ device \notin backendDevices
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("requestDevice", p, device, adapter, "none"))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("requestDevice", device, "none", "device", p, adapter, "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 3: "Let p be a new Promise."
MapAsyncCall(p, device, buffer) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptDeviceOf(buffer) = device
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("map", p, device, "none", buffer))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("mapAsync", device, buffer, "buffer", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 2.2: "Return a promise rejected with OperationError."
MapAsyncRejectedCall(p, device, buffer) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptDeviceOf(buffer) = device
    /\ calls' = Append(calls, CallRecord("map", p, device, "none", buffer))
    /\ UNCHANGED <<settles, scriptVars, timelineVars, backendVars, scopeVars,
                   requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Step 2: "Let promise be a new promise."
OnSubmittedWorkDoneCall(p, device) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("workDone", p, device, "none", "none"))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("workDone", device, "none", "none", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Step 2: "Let promise be a new promise."
PipelineAsyncCall(kind, p, device, pipeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(pipeline) = "none"
    /\ pipeline \notin backendDevices
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord(kind, p, device, "none", pipeline))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg(IF kind = "computePipeline"
                    THEN "createComputePipelineAsync"
                    ELSE "createRenderPipelineAsync",
                   device, pipeline, kind, p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
CreateComputePipelineAsyncCall(p, device, pipeline) ==
    PipelineAsyncCall("computePipeline", p, device, pipeline)

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
CreateRenderPipelineAsyncCall(p, device, pipeline) ==
    PipelineAsyncCall("renderPipeline", p, device, pipeline)

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Step 2: "Let promise be a new promise."
GetCompilationInfoCall(p, device, module) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(module) = "shaderModule"
    /\ ScriptDeviceOf(module) = device
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("compilationInfo", p, device, "none", module))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("compilationInfo", device, module, "shaderModule", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Step 2: "Let promise be a new promise."
PopErrorScopeCall(p, device) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ calls' = Append(calls, CallRecord("errorScope", p, device, "none", "none"))
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("popErrorScope", device, "none", "none", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueue, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-create-a-new-webgpu-object>
\* Step 2: "Let object be a new instance of T."
CreateObject(object, device, kind) ==
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(object) = "none"
    /\ ~Owned(object)
    /\ object \notin backendDevices /\ object \notin backendAdapters
    /\ kind \in {"buffer", "texture", "querySet", "shaderModule", "sampler",
                 "textureView", "bindGroup", "bindGroupLayout", "pipelineLayout",
                 "computePipeline", "renderPipeline", "commandBuffer",
                 "renderBundle"}
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ scriptObjects' = scriptObjects \cup {object}
    /\ scriptKinds' = ReplaceValue(scriptKinds, object, kind)
    /\ scriptDevices' = ReplaceValue(scriptDevices, object, device)
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("createObject", device, object, kind, "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptDeviceAdapter, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* Step 1.1.1 (Content timeline): "Resolve promise with pipeline."
ResolveObject(object, device, kind) ==
    LET message == IF contentTimelineQueue = <<>>
                   THEN EmptyContentMsg ELSE Head(contentTimelineQueue)
    IN
    /\ contentTimelineQueue # <<>>
    /\ message.type = "resolveObject"
    /\ message.object = object
    /\ message.device = device
    /\ message.objectKind = kind
    /\ KindOf(object) = kind
    /\ OwnerMatches(device, object)
    /\ ScriptKind(object) = "none"
    /\ contentTimelineQueue' = Tail(contentTimelineQueue)
    /\ scriptObjects' = scriptObjects \cup {object}
    /\ scriptKinds' = ReplaceValue(scriptKinds, object, kind)
    /\ scriptDevices' = ReplaceValue(scriptDevices, object, device)
    /\ UNCHANGED <<calls, settles, scriptDeviceAdapter, deviceTimelineQueue,
                   queueTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 1.1 (Content timeline): "Resolve promise with a new GPUAdapter encapsulating adapter."
AdapterCreated(request, adapter) ==
    LET message == IF contentTimelineQueue = <<>>
                   THEN EmptyContentMsg ELSE Head(contentTimelineQueue)
    IN
    /\ contentTimelineQueue # <<>>
    /\ message.type = "createAdapter"
    /\ message.request = request
    /\ message.object = adapter
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ adapter \in backendAdapters
    /\ ScriptKind(adapter) = "none"
    /\ contentTimelineQueue' = Tail(contentTimelineQueue)
    /\ scriptObjects' = scriptObjects \cup {adapter}
    /\ scriptKinds' = ReplaceValue(scriptKinds, adapter, "adapter")
    /\ UNCHANGED <<calls, settles, scriptDevices, scriptDeviceAdapter,
                   deviceTimelineQueue, queueTimelineQueue, backendVars,
                   scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 1 (Content timeline): "Let gpuDevice be a new GPUDevice instance."
\* Step 2 (Content timeline): "Set gpuDevice.[[device]] to device."
\* Step 3 (Content timeline): "Set device.[[content device]] to gpuDevice."
DeviceCreated(request, device, queue) ==
    LET message == IF contentTimelineQueue = <<>>
                   THEN EmptyContentMsg ELSE Head(contentTimelineQueue)
        adapter == CallAdapter(request)
    IN
    /\ contentTimelineQueue # <<>>
    /\ message.type = "createDevice"
    /\ message.request = request
    /\ message.object = device
    /\ message.queue = queue
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ device \in backendDevices
    /\ BackendQueueDevice(queue) = device
    /\ ScriptKind(adapter) = "adapter"
    /\ ScriptKind(device) = "none"
    /\ ScriptKind(queue) = "none"
    /\ contentTimelineQueue' = Tail(contentTimelineQueue)
    /\ scriptObjects' = scriptObjects \cup {device, queue}
    /\ scriptKinds' = ReplaceValue(ReplaceValue(scriptKinds, device, "device"),
                                   queue, "queue")
    /\ scriptDevices' = ReplaceValue(scriptDevices, queue, device)
    /\ scriptDeviceAdapter' = ReplaceValue(scriptDeviceAdapter, device, adapter)
    /\ UNCHANGED <<calls, settles, deviceTimelineQueue, queueTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Step 7: "Issue the subsequent steps on the Device timeline of this.[[device]]."
BufferUnmapCall(buffer) ==
    /\ ScriptKind(buffer) = "buffer"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("unmap", "none", buffer, "buffer", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* Step 2: "Issue the subsequent steps on the Device timeline of this.[[device]]."
BufferDestroyCall(buffer) ==
    /\ ScriptKind(buffer) = "buffer"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("destroyBuffer", "none", buffer, "buffer", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* Step 1 (Content timeline): "Issue the subsequent steps on the device timeline."
TextureDestroyCall(texture) ==
    /\ ScriptKind(texture) = "texture"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("destroyTexture", "none", texture, "texture", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Step 1 (Content timeline): "Issue the subsequent steps on the device timeline."
QuerySetDestroyCall(querySet) ==
    /\ ScriptKind(querySet) = "querySet"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("destroyQuerySet", "none", querySet, "querySet", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
\* Step 2: "Issue the subsequent steps on the Device timeline of this."
DeviceDestroyCall(device) ==
    /\ ScriptKind(device) = "device"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("destroyDevice", device, device, "device", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
\* Step 1: "Issue the subsequent steps on the Device timeline of this."
PushErrorScopeCall(device, filter) ==
    /\ ScriptKind(device) = "device"
    /\ filter \in {"validation", "out-of-memory", "internal"}
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("pushErrorScope", device, "none", "none", "none", "none", "none", <<filter>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Step 1: "Issue the subsequent steps on the Device timeline of this:"
QueueSubmitCall(queue, cbs) ==
    /\ ScriptKind(queue) = "queue"
    /\ \A cb \in Range(cbs) : ScriptKind(cb) = "commandBuffer"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("submit", ScriptDeviceOf(queue), queue, "queue", "none",
                    "none", queue, cbs))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Step 7: "Issue the subsequent steps on the Device timeline of this."
QueueWriteBufferCall(queue, buffer) ==
    /\ ScriptKind(queue) = "queue"
    /\ ScriptKind(buffer) = "buffer"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("writeBuffer", ScriptDeviceOf(queue), buffer, "buffer", "none",
                    "none", queue, <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Step 4: "Issue the subsequent steps on the Device timeline of this."
QueueWriteTextureCall(queue, texture) ==
    /\ ScriptKind(queue) = "queue"
    /\ ScriptKind(texture) = "texture"
    /\ Len(deviceTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Append(deviceTimelineQueue,
          DeviceMsg("writeTexture", ScriptDeviceOf(queue), texture, "texture",
                    "none", "none", queue, <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#promise-ordering>
Settle(p) ==
    /\ settles' = Append(settles, p)
    /\ UNCHANGED <<calls, scriptVars, timelineVars, backendVars, scopeVars,
                   requestVars, lifecycleVars, violationVars>>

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
\* Device timeline: messages from content.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 3: "Set adapter to either:"
RequestAdapterDevice(request, adapter) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ CallAdapter(request) = adapter
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "requestAdapter"
    /\ message.request = request
    /\ message.object = adapter
    /\ Len(queueTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ queueTimelineQueue' = Append(queueTimelineQueue,
          QueueJob("requestAdapter", request, "none", adapter, "adapter",
                   adapter, "none"))
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 3.4: "Let device be the result of creating a new device from adapter with descriptor."
RequestDeviceDevice(request, adapter, device, queue) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ CallDevice(request) = device
    /\ CallAdapter(request) = adapter
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "requestDevice"
    /\ message.request = request
    /\ message.device = device
    /\ message.adapter = adapter
    /\ adapter \in backendAdapters
    /\ AdapterStateOf(adapter) = "valid"
    /\ Len(queueTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ queueTimelineQueue' = Append(queueTimelineQueue,
          QueueJob("requestDevice", request, device, "none", "device",
                   adapter, queue))
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Step 3: "Issue the synchronization steps on the Device timeline of this."
OnSubmittedWorkDoneDevice(request, device) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ request \in Called /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "workDone"
    /\ message.request = request
    /\ message.device = device
    /\ IsBackendDevice(device)
    /\ Len(queueTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF device \notin lost
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("workDone", request, device, "none", "none", "none", "none"))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Step 3: "Issue the synchronization steps on the Device timeline of this."
GetCompilationInfoDevice(request, device, module) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ request \in Called /\ CallKind(request) = "compilationInfo"
    /\ CallDevice(request) = device
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "compilationInfo"
    /\ message.request = request
    /\ message.device = device
    /\ message.object = module
    /\ IsBackendDevice(device)
    /\ Len(queueTimelineQueue) < QueueBound
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ queueTimelineQueue' = Append(queueTimelineQueue,
          QueueJob("compilationInfo", request, device, module, "shaderModule",
                   "none", "none"))
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   backendVars, scopeVars, requestVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Step 1 (Device timeline): "If any of the following conditions are unsatisfied, return."
UnmapDevice(buffer) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "unmap"
    /\ message.object = buffer
    /\ Owned(buffer) /\ KindOf(buffer) = "buffer"
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Step 1 (Device timeline): "If any of the following requirements are unmet, generate a validation error, invalidate each GPUCommandBuffer in commandBuffers and return."
Submit(device, cbs, errored) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
        cbSet == Range(cbs)
        unique == IsUnique(cbs)
        invalidTarget == \E cb \in cbSet : Tainted(device, {cb})
        unavailableUsed == SubmitUnavailable(device, cbs)
        isLost == device \in lost
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "submit"
    /\ message.device = device
    /\ IsBackendQueue(message.queue)
    /\ BackendQueueDevice(message.queue) = device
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
          IF isLost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ invalid' = IF isLost THEN invalid ELSE invalid \cup cbSet
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF ~errored /\ ~isLost /\ Len(queueTimelineQueue) < QueueBound
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("submit", "none", device, "none", "none", "none", message.queue))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   adapterVars, deviceVars, owners, kinds, lost, dependencies,
                   unavailable, destroyed, commandBuffers, scopeVars,
                   requestVars, lifecycleVars, acceptedQueueState,
                   stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Step 1 (Device timeline): "If any of the following conditions are unsatisfied, generate a validation error and return."
WriteBuffer(device, buffer, errored) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "writeBuffer"
    /\ message.device = device
    /\ message.object = buffer
    /\ IsBackendQueue(message.queue)
    /\ BackendQueueDevice(message.queue) = device
    /\ acceptedInvalid' =
          IF Tainted(device, {buffer}) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {buffer} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~BufferStateOk(device, buffer) /\ ~errored /\ device \notin lost
          THEN acceptedQueueState \cup {buffer} ELSE acceptedQueueState
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF ~errored /\ device \notin lost /\ Len(queueTimelineQueue) < QueueBound
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("writeBuffer", "none", device, buffer, "buffer",
                       "none", message.queue))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   adapterVars, deviceVars, owners, kinds, invalid, lost,
                   dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, requestVars, lifecycleVars, acceptedDuplicate,
                   acceptedUnusable, stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Step 3 (Device timeline): "destination.texture.[[destroyed]] is false."
WriteTexture(device, texture, errored) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "writeTexture"
    /\ message.device = device
    /\ message.object = texture
    /\ IsBackendQueue(message.queue)
    /\ BackendQueueDevice(message.queue) = device
    /\ acceptedInvalid' =
          IF Tainted(device, {texture}) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {texture} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~TextureStateOk(device, texture) /\ ~errored /\ device \notin lost
          THEN acceptedQueueState \cup {texture} ELSE acceptedQueueState
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF ~errored /\ device \notin lost /\ Len(queueTimelineQueue) < QueueBound
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("writeTexture", "none", device, texture, "texture",
                       "none", message.queue))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   adapterVars, deviceVars, owners, kinds, invalid, lost,
                   dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, requestVars, lifecycleVars, acceptedDuplicate,
                   acceptedUnusable, stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 3 (Device timeline): "this must be valid to use with ... this.[[internal state]] is "available"."
MapAsyncDevice(device, buffer, errored) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
        request == message.request
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "mapAsync"
    /\ message.device = device
    /\ message.object = buffer
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ acceptedInvalid' =
          IF Tainted(device, {buffer}) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {buffer} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~BufferStateOk(device, buffer) /\ ~errored /\ device \notin lost
          THEN acceptedQueueState \cup {buffer} ELSE acceptedQueueState
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF ~errored /\ device \notin lost /\ Len(queueTimelineQueue) < QueueBound
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("map", request, device, buffer, "buffer", "none", "none"))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   adapterVars, deviceVars, owners, kinds, invalid, lost,
                   dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, requestVars, lifecycleVars, acceptedDuplicate,
                   acceptedUnusable, stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
\* Step 1 (Device timeline): "Let scope be a new GPU error scope."
\* Step 2 (Device timeline): "Set scope.[[filter]] to filter."
\* Step 3 (Device timeline): "Push scope onto this.[[errorScopeStack]]."
PushErrorScope(device, filter) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "pushErrorScope"
    /\ message.device = device
    /\ filter \in {"validation", "out-of-memory", "internal"}
    /\ message.args[1] = filter
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ errorScopes' =
          ReplaceValue(errorScopes, device,
            Append(StackOf(device), [filter |-> filter, errors |-> {}]))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, uncapturedPending,
                   violationVars, requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#invalidity>
\* Step 9 (Device timeline): "Let device be a device object."
Create(object, device, deps, errored, kind) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
        async == message.type \in {"createComputePipelineAsync",
                                   "createRenderPipelineAsync"}
    IN
    /\ deviceTimelineQueue # <<>>
    /\ \/ /\ message.type = "createObject"
          /\ message.object = object
          /\ message.device = device
          /\ message.objectKind = kind
       \/ /\ async
          /\ message.object = object
          /\ message.device = device
          /\ message.objectKind = kind
    /\ IsBackendDevice(device)
    /\ ~Owned(object) /\ object \notin commandBuffers
    /\ owners' = owners \cup {<<object, device>>}
    /\ kinds' = ReplaceValue(kinds, object, kind)
    /\ dependencies' = dependencies \cup {<<object, r>> : r \in deps}
    /\ invalid' =
          IF errored \/ Tainted(device, deps) \/ device \in lost
          THEN invalid \cup {object} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(device, deps) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {object} ELSE acceptedInvalid
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {object} ELSE lostViolations
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ IF async /\ Len(queueTimelineQueue) < QueueBound
       THEN queueTimelineQueue' = Append(queueTimelineQueue,
              QueueJob("pipeline", message.request, device, object, kind,
                       "none", "none"))
       ELSE UNCHANGED queueTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueue,
                   adapterVars, deviceVars, lost, unavailable, destroyed,
                   commandBuffers, scopeVars, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
\* Step 2 (Device timeline): "Set this.[[state]] to "ended"."
\* Step 4 (Device timeline): "Set commandBuffer.[[command_list]] to this.[[commands]]."
\* Step 5 (Device timeline): "Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]]."
Finish(object, device, deps, errored, kind) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "createObject"
    /\ message.object = object
    /\ message.device = device
    /\ message.objectKind = "commandBuffer"
    /\ IsBackendDevice(device)
    /\ ~Owned(object) /\ object \notin commandBuffers
    /\ owners' = owners \cup {<<object, device>>}
    /\ kinds' = ReplaceValue(kinds, object, kind)
    /\ commandBuffers' = commandBuffers \cup {object}
    /\ dependencies' = dependencies \cup {<<object, r>> : r \in deps}
    /\ invalid' =
          IF errored \/ Tainted(device, deps) \/ device \in lost
          THEN invalid \cup {object} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(device, deps) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {object} ELSE acceptedInvalid
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {object} ELSE lostViolations
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, adapterVars, deviceVars, lost,
                   unavailable, destroyed, scopeVars, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Step 1 (Device timeline): "If this is lost:"
\* Step 2 (Device timeline): "If any of the following requirements are unmet..."
\* Step 3 (Device timeline): "Let scope be the result of popping an item off of this.[[errorScopeStack]]."
\* Step 4 (Device timeline): "Let error be any one of the items in scope.[[errors]], or null if there are none."
PopErrorScope(device, result, request) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
        stack == StackOf(device)
        isLost == device \in lost
        top == IF Len(stack) > 0
               THEN stack[Len(stack)]
               ELSE [filter |-> "none", errors |-> {}]
        resultOk ==
          IF isLost THEN result = "null"
          ELSE IF Len(stack) = 0 THEN result = "operation-error"
          ELSE IF top.errors = {} THEN result = "null"
          ELSE result \in top.errors
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type = "popErrorScope"
    /\ message.request = request
    /\ message.device = device
    /\ request \in Called
    /\ CallKind(request) = "errorScope"
    /\ CallDevice(request) = device
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ scopeViolations' =
          IF resultOk THEN scopeViolations
          ELSE scopeViolations \cup {<<device, "pop">>}
    /\ errorScopes' =
          IF isLost \/ Len(stack) = 0 THEN errorScopes
          ELSE ReplaceValue(errorScopes, device, RemoveLast(stack))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, backendVars, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, lostViolations,
                   lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* Step 1 (Device timeline): "Set this.[[internal state]] to "destroyed"."
\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* Step 1 (Device timeline): "Set this.[[destroyed]] to true."
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Step 1 (Device timeline): "Set this.[[destroyed]] to true."
DestroyObject(object) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ deviceTimelineQueue # <<>>
    /\ message.type \in {"destroyBuffer", "destroyTexture", "destroyQuerySet"}
    /\ message.object = object
    /\ Owned(object)
    /\ KindOf(object) = message.objectKind
    /\ KindOf(object) \in {"buffer", "texture", "querySet"}
    /\ object \notin destroyed
    /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
    /\ destroyed' = destroyed \cup {object}
    /\ unavailable' = unavailable \ {object}
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, adapterVars, deviceVars, owners,
                   kinds, invalid, lost, dependencies, commandBuffers,
                   scopeVars, acceptedInvalid, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, lostViolations, requestVars,
                   lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 4: "Set this.[[internal state]] to "unavailable"."
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
\* Step 4.2: "Set b.[[mapping]] to ? initialize an active buffer mapping..."
SetUnavailable(object) ==
    /\ KindOf(object) = "buffer"
    /\ Owned(object)
    /\ object \notin invalid
    /\ object \notin destroyed
    /\ object \notin unavailable
    /\ unavailable' = unavailable \cup {object}
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, adapterVars,
                   deviceVars, owners, kinds, invalid, lost, dependencies,
                   destroyed, commandBuffers, errorScopes, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations,
                   lostViolations, requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Step 4 (Device timeline): "Set this.[[internal state]] to "available"."
SetAvailable(object) ==
    /\ KindOf(object) = "buffer"
    /\ object \in unavailable
    /\ object \notin destroyed
    /\ unavailable' = unavailable \ {object}
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, adapterVars,
                   deviceVars, owners, kinds, invalid, lost, dependencies,
                   destroyed, commandBuffers, errorScopes, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, scopeViolations,
                   lostViolations, requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#lose-the-device>
\* Step 1: "Invalidate device."
LoseDevice(device, reason) ==
    LET message == IF deviceTimelineQueue = <<>>
                   THEN EmptyDeviceMsg ELSE Head(deviceTimelineQueue)
    IN
    /\ device \notin lost
    /\ IsBackendDevice(device)
    /\ \/ /\ reason = "destroyed"
          /\ deviceTimelineQueue # <<>>
          /\ message.type = "destroyDevice"
          /\ message.device = device
          /\ deviceTimelineQueue' = Tail(deviceTimelineQueue)
       \/ /\ reason = "unknown"
          /\ deviceTimelineQueue' = deviceTimelineQueue
    /\ lost' = lost \cup {device}
    /\ invalid' = invalid \cup {device}
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueue,
                   contentTimelineQueue, adapterVars, deviceVars, owners,
                   kinds, dependencies, unavailable, destroyed,
                   commandBuffers, scopeVars, acceptedInvalid,
                   acceptedDuplicate, acceptedUnusable, acceptedQueueState,
                   stateViolations, scopeViolations, lostViolations,
                   requestVars, lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#lose-the-device>
\* Step 2.1 (Content timeline): "Resolve device.lost with a new GPUDeviceLostInfo..."
DeviceLostResolved(device, reason) ==
    /\ device \in lost
    /\ device \notin lostResolved
    /\ ScriptKind(device) = "device"
    /\ lostResolved' = lostResolved \cup {device}
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, backendVars,
                   scopeVars, requestVars, violationVars>>

---------------------------------------------------------------------------
\* Queue timeline: wgpu completions. Each completion removes its job from
\* queueTimelineQueue and issues the resulting device-timeline steps.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Step 4 (Device timeline): "Issue the resolution steps on contentTimeline."
AdapterReady(request, adapter, outcome) ==
    LET job == FindJob(queueTimelineQueue, "requestAdapter", request)
    IN
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ job.type = "requestAdapter"
    /\ job.request = request
    /\ job.object = adapter
    /\ outcome \in {"adapter", "null"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "requestAdapter", request)
    /\ \/ /\ outcome = "adapter"
          /\ adapter \notin backendAdapters
          /\ backendAdapters' = backendAdapters \cup {adapter}
          /\ adapterState' = ReplaceValue(adapterState, adapter, "valid")
          /\ Len(contentTimelineQueue) < QueueBound
          /\ contentTimelineQueue' = Append(contentTimelineQueue,
                ContentMsg("createAdapter", request, adapter, "none", "none", "adapter"))
       \/ /\ outcome = "null"
          /\ UNCHANGED <<backendAdapters, adapterState, contentTimelineQueue>>
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   deviceVars, objectVars, scopeVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Step 3.4: "Let device be the result of creating a new device from adapter with descriptor."
\* Step 3.5: "Set adapter.[[adapter]].[[state]] to "consumed"."
DeviceReady(request, device, queue, outcome) ==
    LET job == FindJob(queueTimelineQueue, "requestDevice", request)
        adapter == job.adapter
    IN
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ CallDevice(request) = device
    /\ job.type = "requestDevice"
    /\ job.request = request
    /\ job.device = device
    /\ job.queue = queue
    /\ outcome \in {"created", "operation-error"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "requestDevice", request)
    /\ \/ /\ outcome = "created"
          /\ adapter \in backendAdapters
          /\ AdapterStateOf(adapter) = "valid"
          /\ device \notin backendDevices
          /\ ~IsBackendQueue(queue)
          /\ backendDevices' = backendDevices \cup {device}
          /\ backendQueues' = backendQueues \cup {<<queue, device>>}
          /\ backendDeviceAdapter' = ReplaceValue(backendDeviceAdapter, device, adapter)
          /\ adapterState' = ReplaceValue(adapterState, adapter, "consumed")
          /\ Len(contentTimelineQueue) < QueueBound
          /\ contentTimelineQueue' = Append(contentTimelineQueue,
                ContentMsg("createDevice", request, device, device, queue, "device"))
       \/ /\ outcome = "operation-error"
          /\ UNCHANGED <<backendDevices, backendQueues, backendDeviceAdapter,
                        adapterState, contentTimelineQueue>>
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   backendAdapters, owners, kinds, invalid, lost,
                   dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Step 3 (Device timeline): "Listen for timeline event event on this.[[device]]..."
PipelineComplete(request, device, outcome) ==
    LET job == FindJob(queueTimelineQueue, "pipeline", request)
    IN
    /\ request \in Called
    /\ CallKind(request) \in {"computePipeline", "renderPipeline"}
    /\ CallDevice(request) = device
    /\ job.type = "pipeline"
    /\ job.request = request
    /\ job.device = device
    /\ outcome \in {"created", "validation-error", "internal-error", "lost"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "pipeline", request)
    /\ IF outcome \in {"created", "lost"}
       THEN /\ Len(contentTimelineQueue) < QueueBound
            /\ contentTimelineQueue' = Append(contentTimelineQueue,
                  ContentMsg("resolveObject", request, job.object, device,
                             "none", job.objectKind))
       ELSE UNCHANGED contentTimelineQueue
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   backendVars, scopeVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 5 (Device timeline): "When either of the following events occur..."
MapComplete(request, device, buffer, outcome) ==
    LET job == FindJob(queueTimelineQueue, "map", request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ job.type = "map"
    /\ job.request = request
    /\ job.device = device
    /\ job.object = buffer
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
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "map", request)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars,
                   lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Step 1: "Let event occur upon the completion of"
\* Step 2: "Listen for timeline event event"
WorkDoneComplete(request, device) ==
    LET job == FindJob(queueTimelineQueue, "workDone", request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    /\ job.type = "workDone"
    /\ job.request = request
    /\ job.device = device
    /\ device \notin lost
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "workDone", request)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, lifecycleVars,
                   violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Step 1: "Let event occur upon the (successful or unsuccessful) completion of"
\* Step 2: "Listen for timeline event event"
CompilationInfoComplete(request, device) ==
    LET job == FindJob(queueTimelineQueue, "compilationInfo", request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "compilationInfo"
    /\ CallDevice(request) = device
    /\ job.type = "compilationInfo"
    /\ job.request = request
    /\ job.device = device
    /\ device \notin lost
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ completedRequests' = completedRequests \cup {request}
    /\ queueTimelineQueue' = DropJob(queueTimelineQueue, "compilationInfo", request)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueue,
                   contentTimelineQueue, backendVars, scopeVars, lifecycleVars,
                   violationVars>>

---------------------------------------------------------------------------
\* Errors and error scopes.

HasCurrentScope(stack, kind) ==
    \E i \in 1..Len(stack) : stack[i].filter = kind

AddErrorToScope(stack, kind) ==
    LET matching == {i \in 1..Len(stack) : stack[i].filter = kind}
    IN IF matching = {}
       THEN stack
       ELSE LET index == CHOOSE i \in matching : \A j \in matching : j <= i
            IN [stack EXCEPT ![index].errors = @ \cup {kind}]

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Step 1: "Let scope be the current error scope for error and device."
\* Step 2: "If scope is not undefined:"
\* Step 2.1: "Append error to scope.[[errors]]."
DispatchError(device, kind, captured) ==
    LET stack == StackOf(device)
        current == HasCurrentScope(stack, kind)
        isLost == device \in lost
    IN
    /\ IsBackendDevice(device)
    /\ scopeViolations' =
          IF isLost THEN scopeViolations \cup {<<device, "error-on-lost">>}
          ELSE IF (captured = "captured") # current
          THEN scopeViolations \cup {<<device, "attribution">>}
          ELSE scopeViolations
    /\ lostViolations' =
          IF isLost THEN lostViolations \cup {device} ELSE lostViolations
    /\ errorScopes' =
          IF isLost THEN errorScopes
          ELSE ReplaceValue(errorScopes, device, AddErrorToScope(stack, kind))
    /\ uncapturedPending' =
          IF isLost \/ current THEN uncapturedPending
          ELSE ReplaceValue(uncapturedPending, device, Append(PendingOf(device), kind))
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, backendVars,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, requestVars,
                   lifecycleVars>>

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Step 1.1: "Fire a GPUUncapturedErrorEvent named"
UncapturedError(device, kind) ==
    LET pending == PendingOf(device)
    IN
    /\ pending # <<>>
    /\ pending[1] = kind
    /\ uncapturedPending' = ReplaceValue(uncapturedPending, device, Tail(pending))
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, backendVars,
                   errorScopes, violationVars, requestVars, lifecycleVars>>

---------------------------------------------------------------------------

Next ==
    \* Content timeline calls.
    \/ \E p \in Promises, a \in Objects : RequestAdapterCall(p, a)
    \/ \E p \in Promises, d \in Devices : OnSubmittedWorkDoneCall(p, d)
    \/ \E p \in Promises, d \in Devices, a \in Objects :
          RequestDeviceCall(p, d, a)
    \/ \E p \in Promises, d \in Devices, b \in Objects :
          MapAsyncCall(p, d, b) \/ MapAsyncRejectedCall(p, d, b)
    \/ \E p \in Promises, d \in Devices, o \in Objects :
          GetCompilationInfoCall(p, d, o)
          \/ CreateComputePipelineAsyncCall(p, d, o)
          \/ CreateRenderPipelineAsyncCall(p, d, o)
          \/ PopErrorScopeCall(p, d)
    \/ \E o \in Objects, d \in Devices, kind \in {"buffer", "texture", "querySet",
          "shaderModule", "sampler", "textureView", "bindGroup",
          "bindGroupLayout", "pipelineLayout", "computePipeline",
          "renderPipeline", "commandBuffer", "renderBundle"} :
          CreateObject(o, d, kind)
    \/ \E o \in Objects, d \in Devices, kind \in {"computePipeline", "renderPipeline"} :
          ResolveObject(o, d, kind)
    \/ \E r \in Promises, o \in Objects : AdapterCreated(r, o)
    \/ \E r \in Promises, d \in Devices, q \in Objects : DeviceCreated(r, d, q)
    \/ \E o \in Objects : BufferUnmapCall(o) \/ BufferDestroyCall(o)
          \/ TextureDestroyCall(o) \/ QuerySetDestroyCall(o)
          \/ DeviceDestroyCall(o)
    \/ \E d \in Devices, f \in {"validation", "out-of-memory", "internal"} :
          PushErrorScopeCall(d, f)
    \/ \E q \in Objects, n \in 0..2 :
         \E cbs \in [1..n -> Objects] : QueueSubmitCall(q, cbs)
    \/ \E q \in Objects, o \in Objects :
          QueueWriteBufferCall(q, o) \/ QueueWriteTextureCall(q, o)
    \/ \E p \in Promises : MaySettle(p) /\ Settle(p)

    \* Device timeline: messages and state steps.
    \/ \E r \in Promises, a \in Objects : RequestAdapterDevice(r, a)
    \/ \E r \in Promises, a \in Objects, d \in Devices, q \in Objects :
          RequestDeviceDevice(r, a, d, q)
    \/ \E r \in Promises, d \in Devices : OnSubmittedWorkDoneDevice(r, d)
    \/ \E r \in Promises, d \in Devices, m \in Objects :
          GetCompilationInfoDevice(r, d, m)
    \/ \E o \in Objects : UnmapDevice(o) \/ SetUnavailable(o) \/ SetAvailable(o)
          \/ DestroyObject(o)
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
    \/ \E d \in Devices, f \in {"validation", "out-of-memory", "internal"} :
          PushErrorScope(d, f)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects,
         errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ \E kind \in {"buffer", "texture", "querySet", "bindGroup",
                           "textureView", "sampler", "shaderModule",
                           "bindGroupLayout", "pipelineLayout",
                           "computePipeline", "renderPipeline",
                           "renderBundle"} :
               Create(o, d, deps, errored, kind)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects,
         errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ Finish(o, d, deps, errored, "commandBuffer")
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
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"} : LoseDevice(d, reason)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"} : DeviceLostResolved(d, reason)

    \* Queue timeline completions.
    \/ \E r \in Promises, a \in Objects, outcome \in {"adapter", "null"} :
          AdapterReady(r, a, outcome)
    \/ \E r \in Promises, d \in Devices, q \in Objects,
         outcome \in {"created", "operation-error"} :
          DeviceReady(r, d, q, outcome)
    \/ \E r \in Promises, d \in Devices,
         outcome \in {"created", "validation-error", "internal-error", "lost"} :
          PipelineComplete(r, d, outcome)
    \/ \E r \in Promises, d \in Devices, b \in Objects,
         outcome \in {"mapped", "failed", "aborted"} :
          MapComplete(r, d, b, outcome)
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices : CompilationInfoComplete(r, d)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"} :
          /\ d \notin lost
          /\ LET stack == StackOf(d)
                 captured == IF HasCurrentScope(stack, kind)
                             THEN "captured" ELSE "uncaptured"
             IN DispatchError(d, kind, captured)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"} :
          UncapturedError(d, kind)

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
    /\ \A pair \in owners : pair[2] \in backendDevices
    /\ \A pair \in kinds : Owned(pair[1])
    /\ \A pair \in backendQueues : pair[2] \in backendDevices
    /\ \A pair \in scriptDevices : ScriptKind(pair[2]) = "device"
    /\ \A pair \in scriptDeviceAdapter : ScriptKind(pair[2]) = "adapter"

InvalidStaysInvalid == [][invalid \subseteq invalid']_vars
DestroyedStaysDestroyed == [][destroyed \subseteq destroyed']_vars
PromisesSettle == \A p \in Promises : (p \in Called) ~> (p \in Settled)
=============================================================================
