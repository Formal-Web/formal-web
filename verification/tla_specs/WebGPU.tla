------------------------------ MODULE WebGPU -------------------------------
(* Models the WebGPU timelines and object lifecycle.                       *)
(*                                                                         *)
(* Each definition links to the algorithm it models. "Step N" is the       *)
(* numbering of that algorithm's list, nested steps as N.M. Quoted words   *)
(* are fragments of the steps.                                             *)
(*                                                                         *)
(* QUEUE ASYNC POINTS                                                      *)
(* The three timelines are separate queues. A step that issues work on     *)
(* another timeline appends a message or job to that timeline's queue:     *)
(*   contentTimelineQueues  content steps issued by a completion or error  *)
(*   deviceTimelineQueues   Device steps issued by a content call          *)
(*   queueTimelineQueues    Queue steps issued by a Device step            *)
(*   pendingDeviceTimelineEvents  asynchronous wgpu calls whose listener   *)
(*                          steps run on the Device timeline               *)
(* Every enqueue quotes the spec step that issues those steps; the action  *)
(* that consumes a queue head quotes the steps it runs. Settle consumes    *)
(* a resolution message and runs the content timeline steps of the         *)
(* algorithm that issued it.                                               *)
(*                                                                         *)
(* Note: wgpu performs the Queue timeline work itself, so the model treats *)
(* the completion of a job as the Queue timeline steps of its owning       *)
(* algorithm running at that point.                                        *)
(*                                                                         *)
(* Actions are named after the method or algorithm of WebGPU that they     *)
(* model.                                                                  *)
(***************************************************************************)
EXTENDS Naturals, Sequences, FiniteSets, TLC

CONSTANTS Promises, Devices, Objects, QueueBound, ContentTimelines

VARIABLES
    calls, settles,
    scriptObjects, scriptKinds, scriptDevices, scriptDeviceAdapter,
    scriptTimelines, scriptPendingMaps, scriptMappings, scriptMappedViews,
    deviceTimelineQueues, queueTimelineQueues, contentTimelineQueues,
    queueLastJob, queueExecuted, lastBufferUse, waits, ran, mapSuccesses,
    backendAdapters, adapterState,
    backendDevices, backendQueues, backendDeviceAdapter,
    owners, kinds, invalid, lost, dependencies, unavailable, destroyed,
    commandBuffers,
    errorScopes, uncapturedPending, completedRequests,
    pendingDeviceTimelineEvents,
    lostResolved,
    usageScopes, usageScopeResults,
    acceptedInvalid, acceptedDuplicate, acceptedUnusable, acceptedQueueState,
    stateViolations, scopeViolations, lostViolations

promiseVars == <<calls, settles>>
scriptVars == <<scriptObjects, scriptKinds, scriptDevices, scriptDeviceAdapter,
                scriptTimelines, scriptPendingMaps, scriptMappings,
                scriptMappedViews>>
timelineVars == <<deviceTimelineQueues, queueTimelineQueues, contentTimelineQueues>>
waitVars == <<queueLastJob, queueExecuted, lastBufferUse, waits, ran, mapSuccesses>>
adapterVars == <<backendAdapters, adapterState>>
deviceVars == <<backendDevices, backendQueues, backendDeviceAdapter>>
objectVars == <<owners, kinds, invalid, lost, dependencies, unavailable,
                destroyed, commandBuffers>>
scopeVars == <<errorScopes, uncapturedPending>>
requestVars == <<completedRequests, pendingDeviceTimelineEvents>>
lifecycleVars == <<lostResolved, usageScopes, usageScopeResults>>
violationVars == <<acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                  acceptedQueueState, stateViolations, scopeViolations,
                  lostViolations>>
backendVars == <<adapterVars, deviceVars, objectVars>>
vars == <<promiseVars, scriptVars, timelineVars, backendVars, scopeVars,
          requestVars, lifecycleVars, violationVars, waitVars>>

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
ScriptTimelineOf(o) == ValueOf(scriptTimelines, o, "none")
ScriptDeviceAdapter(d) == ValueOf(scriptDeviceAdapter, d, "none")

DeviceQueue(deviceId) == ValueOf(deviceTimelineQueues, deviceId, <<>>)
QueueTimeline(queueId) == ValueOf(queueTimelineQueues, queueId, <<>>)
ContentQueue(timelineId) == ValueOf(contentTimelineQueues, timelineId, <<>>)
QueueLastJob(queueId) == ValueOf(queueLastJob, queueId, 0)
QueueExecuted(queueId) == ValueOf(queueExecuted, queueId, 0)
LastBufferUse(buffer) == ValueOf(lastBufferUse, buffer, 0)

Enqueue(queues, key, item) ==
    ReplaceValue(queues, key, Append(ValueOf(queues, key, <<>>), item))

Dequeue(queues, key) ==
    ReplaceValue(queues, key, Tail(ValueOf(queues, key, <<>>)))

WaitRecord(request, kind, device, queue, object, point, maxPoint, lastUse) ==
    [request |-> request, kind |-> kind, device |-> device, queue |-> queue,
     object |-> object, point |-> point, maxPoint |-> maxPoint, lastUse |-> lastUse]

NoWait == WaitRecord("none", "none", "none", "none", "none", 0, 0, 0)

WaitSatisfied(wait) ==
    \E point \in wait.point..wait.maxPoint :
        QueueExecuted(wait.queue) >= point

WaitActive(request) ==
    \E wait \in waits : wait.request = request

WaitFor(request) ==
    IF WaitActive(request)
    THEN CHOOSE wait \in waits : wait.request = request
    ELSE NoWait

CallIndex(request) ==
    CHOOSE i \in 1..Len(calls) : calls[i].promise = request

\* <https://www.w3.org/TR/webgpu/#promise-ordering>
EarlierWorkDoneEnded(request, device) ==
    LET index == CallIndex(request)
        indices == {i \in 1..(index - 1) :
                      calls[i].device = device /\ calls[i].kind = "workDone"}
    IN indices = {} \/ \A i \in indices : ~WaitActive(calls[i].promise)

\* <https://www.w3.org/TR/webgpu/#promise-ordering>
EarlierPendingMapWaits(request, device) ==
    LET index == CallIndex(request)
        indices == {i \in 1..(index - 1) :
                      calls[i].device = device
                      /\ calls[i].kind = "map"
                      /\ calls[i].promise \notin Settled}
    IN indices = {} \/ \A i \in indices : ~WaitActive(calls[i].promise)

QueueOfDevice(device) ==
    LET matches == {pair \in scriptDevices :
                       pair[2] = device /\ ScriptKind(pair[1]) = "queue"}
    IN IF matches = {} THEN "none"
       ELSE LET pair == CHOOSE p \in matches : TRUE IN pair[1]

PendingMapRequest(request) ==
    \E pair \in scriptPendingMaps : pair[2] = request

PendingMapFor(buffer) ==
    LET matches == {pair \in scriptPendingMaps : pair[1] = buffer}
    IN IF matches = {} THEN "none"
       ELSE LET pair == CHOOSE p \in matches : TRUE IN pair[2]

PendingMapMode(request) ==
    LET matches == {pair \in scriptPendingMaps : pair[2] = request}
    IN IF matches = {} THEN "none"
       ELSE LET pair == CHOOSE p \in matches : TRUE IN pair[3]

MappingMode(buffer) == ValueOf(scriptMappings, buffer, "none")

MappedViews(buffer) == ValueOf(scriptMappedViews, buffer, 0)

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

CallObject(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].object

CallTimeline(request) ==
    LET indices == {i \in 1..Len(calls) : calls[i].promise = request}
    IN IF indices = {} THEN "none"
       ELSE LET index == CHOOSE i \in indices : TRUE IN calls[index].timeline

CallRecord(kind, promise, device, adapter, object, timeline) ==
    [kind |-> kind, promise |-> promise, device |-> device, adapter |-> adapter,
     object |-> object, timeline |-> timeline]

MustPrecede(i, j) ==
    /\ i < j
    /\ calls[i].device = calls[j].device
    /\ calls[j].kind = "workDone"
    /\ calls[i].kind \in {"map", "workDone"}



DeviceMsg(type, device, object, objectKind, request, adapter, queue, args) ==
    [type |-> type, device |-> device, object |-> object,
     objectKind |-> objectKind, request |-> request, adapter |-> adapter,
     queue |-> queue, args |-> args]

EmptyDeviceMsg == DeviceMsg("", "none", "none", "none", "none", "none", "none", <<>>)

ContentMsg(type, request, object, device, queue, objectKind, outcome) ==
    [type |-> type, request |-> request, object |-> object, device |-> device,
     queue |-> queue, objectKind |-> objectKind, outcome |-> outcome]

EmptyContentMsg == ContentMsg("", "none", "none", "none", "none", "none", "")

QueueJob(type, number, device, object, queue, jobCommandBuffers) ==
    [type |-> type, number |-> number, device |-> device, object |-> object,
     queue |-> queue, commandBuffers |-> jobCommandBuffers]

HeadDevice(deviceId) ==
    IF DeviceQueue(deviceId) = <<>> THEN EmptyDeviceMsg
    ELSE Head(DeviceQueue(deviceId))

HeadContent(timelineId) ==
    IF ContentQueue(timelineId) = <<>> THEN EmptyContentMsg
    ELSE Head(ContentQueue(timelineId))

JobBuffers(cbs) ==
    {buffer \in Objects :
        \E pair \in dependencies :
            pair[1] \in Range(cbs)
            /\ pair[2] = buffer
            /\ KindOf(buffer) = "buffer"}

SetLastUses(rel, buffers, number) ==
    (rel \ {pair \in rel : pair[1] \in buffers})
      \cup {<<buffer, number>> : buffer \in buffers}

RECURSIVE LostPendingDeviceTimelineMessages(_)
LostPendingDeviceTimelineMessages(requests) ==
    IF requests = {}
    THEN <<>>
    ELSE LET request == CHOOSE r \in requests : TRUE
         IN << ContentMsg("resolveRequest", request, "none", CallDevice(request),
                          "none", "none", "resolved") >>
            \o LostPendingDeviceTimelineMessages(requests \ {request})

InternalUsages ==
    {"input", "constant", "storage", "storage-read", "attachment",
     "attachment-read"}

\* <https://www.w3.org/TR/webgpu/#compatible-usage-list>
\* "We consider a list U to be a compatible usage list if (and only if) it
\* satisfies any of the following rules:"
CompatibleUsageList(usages) ==
    \/ \A usage \in Range(usages) :
          usage \in {"input", "constant", "storage-read", "attachment-read"}
    \/ \A usage \in Range(usages) : usage = "storage"
    \/ \A usage \in Range(usages) : usage = "attachment"

\* <https://www.w3.org/TR/webgpu/#usage-scope-validation>
\* "A usage scope scope passes usage scope validation if, for each
\* [subresource, usageList] in scope, usageList is a compatible usage list."
UsageScopePasses(scopeId) ==
    \A pair \in usageScopes :
        pair[1][1] = scopeId => CompatibleUsageList(pair[2])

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

EmptyInit ==
    /\ calls = <<>> /\ settles = <<>>
    /\ scriptObjects = {} /\ scriptKinds = {} /\ scriptDevices = {}
    /\ scriptDeviceAdapter = {} /\ scriptTimelines = {}
    /\ scriptPendingMaps = {} /\ scriptMappings = {}
    /\ scriptMappedViews = {}
    /\ deviceTimelineQueues = {} /\ queueTimelineQueues = {}
    /\ contentTimelineQueues = {}
    /\ queueLastJob = {} /\ queueExecuted = {} /\ lastBufferUse = {}
    /\ waits = {} /\ ran = {} /\ mapSuccesses = {}
    /\ backendAdapters = {} /\ adapterState = {}
    /\ backendDevices = {} /\ backendQueues = {} /\ backendDeviceAdapter = {}
    /\ owners = {} /\ kinds = {} /\ invalid = {} /\ lost = {}
    /\ dependencies = {} /\ unavailable = {} /\ destroyed = {}
    /\ commandBuffers = {}
    /\ errorScopes = {} /\ uncapturedPending = {}
    /\ completedRequests = {} /\ pendingDeviceTimelineEvents = {}
    /\ lostResolved = {}
    /\ usageScopes = {} /\ usageScopeResults = {}
    /\ acceptedInvalid = {} /\ acceptedDuplicate = {}
    /\ acceptedUnusable = {} /\ acceptedQueueState = {}
    /\ stateViolations = {} /\ scopeViolations = {} /\ lostViolations = {}

\* Precreated initial state for the safety configurations.
PrecreatedInit ==
    /\ Objects # {} /\ Devices # {} /\ Promises # {} /\ ContentTimelines # {}
    /\ Cardinality(Objects) >= 2
    /\ LET timeline == CHOOSE t \in ContentTimelines : TRUE
           adapter == CHOOSE o \in Objects : TRUE
           queue == CHOOSE o \in (Objects \ {adapter}) : TRUE
           device == CHOOSE d \in Devices : TRUE
       IN
         /\ adapter # device /\ queue # device
         /\ calls = <<>> /\ settles = <<>>
         /\ scriptObjects = {adapter, device, queue}
         /\ scriptKinds = {<<adapter, "adapter">>, <<device, "device">>,
                           <<queue, "queue">>}
         /\ scriptDevices = {<<device, device>>, <<queue, device>>}
         /\ scriptDeviceAdapter = {<<device, adapter>>}
         /\ scriptTimelines = {<<adapter, timeline>>, <<device, timeline>>,
                               <<queue, timeline>>}
         /\ scriptPendingMaps = {} /\ scriptMappings = {}
         /\ scriptMappedViews = {}
         /\ deviceTimelineQueues = {} /\ queueTimelineQueues = {}
         /\ contentTimelineQueues = {}
         /\ queueLastJob = {} /\ queueExecuted = {} /\ lastBufferUse = {}
         /\ waits = {} /\ ran = {} /\ mapSuccesses = {}
         /\ backendAdapters = {adapter}
         /\ adapterState = {<<adapter, "consumed">>}
         /\ backendDevices = {device}
         /\ backendQueues = {<<queue, device>>}
         /\ backendDeviceAdapter = {<<device, adapter>>}
         /\ owners = {} /\ kinds = {} /\ invalid = {} /\ lost = {}
         /\ dependencies = {} /\ unavailable = {} /\ destroyed = {}
         /\ commandBuffers = {}
         /\ errorScopes = {} /\ uncapturedPending = {}
         /\ completedRequests = {} /\ pendingDeviceTimelineEvents = {}
         /\ lostResolved = {}
         /\ usageScopes = {} /\ usageScopeResults = {}
         /\ acceptedInvalid = {} /\ acceptedDuplicate = {}
         /\ acceptedUnusable = {} /\ acceptedQueueState = {}
         /\ stateViolations = {} /\ scopeViolations = {}
         /\ lostViolations = {}

Init == EmptyInit \/ PrecreatedInit

---------------------------------------------------------------------------
\* Error dispatch helpers.

HasCurrentScope(stack, kind) ==
    \E i \in 1..Len(stack) : stack[i].filter = kind

AddErrorToScope(stack, kind) ==
    LET matching == {i \in 1..Len(stack) : stack[i].filter = kind}
    IN IF matching = {}
       THEN stack
       ELSE LET index == CHOOSE i \in matching : \A j \in matching : j >= i
            IN [stack EXCEPT ![index].errors = @ \cup {kind}]

EmptyErrorEffect ==
    [errorScopes |-> errorScopes,
     uncapturedPending |-> uncapturedPending,
     contentTimelineQueues |-> contentTimelineQueues]

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Device timeline steps:
DispatchErrorEffect(device, kind) ==
    LET stack == StackOf(device)
        timeline == ScriptTimelineOf(device)
        current == HasCurrentScope(stack, kind)
        message == ContentMsg("uncapturedError", "none", "none", device, "none",
                              kind, "uncaptured")
    IN
    IF device \in lost
    THEN EmptyErrorEffect
    ELSE
        \* Step 1: "Let scope be the current error scope for error and device."
        IF current
        THEN \* Step 2: "If scope is not undefined:"
             \* Step 2.1: "Append error to scope.[[errors]]."
             \* Step 2.2: "Return."
             [errorScopes |-> ReplaceValue(errorScopes, device, AddErrorToScope(stack, kind)),
              uncapturedPending |-> uncapturedPending,
              contentTimelineQueues |-> contentTimelineQueues]
        ELSE \* Otherwise, issue the following steps to the content timeline:
             \* Step 1: "If the user agent chooses, queue a global task for GPUDevice device"
             [errorScopes |-> errorScopes,
              uncapturedPending |-> ReplaceValue(uncapturedPending, device,
                                    Append(PendingOf(device), kind)),
              contentTimelineQueues |-> IF timeline = "none"
                                        THEN contentTimelineQueues
                                        ELSE Enqueue(contentTimelineQueues, timeline, message)]

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-generate-a-validation-error>
\* Device timeline steps:
GenerateValidationErrorEffect(device) ==
    \* Step 1: "Let error be a new GPUValidationError with an appropriate error message."
    \* Step 2: "Dispatch error error to device."
    DispatchErrorEffect(device, "validation")

ErrorEffect(device, errored) ==
    IF errored THEN GenerateValidationErrorEffect(device) ELSE EmptyErrorEffect

ErrorEffectFits(device, errored, enqueueCount) ==
    LET effect == ErrorEffect(device, errored)
        queuedError == effect.contentTimelineQueues # contentTimelineQueues
    IN Len(ContentQueue(ScriptTimelineOf(device)))
         + (IF queuedError THEN 1 ELSE 0)
         + enqueueCount <= QueueBound

---------------------------------------------------------------------------
\* Content timeline: script calls and object creation.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Content timeline steps:
RequestAdapterCall(p, adapter, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(adapter) = "none"
    /\ adapter \notin backendAdapters
    /\ \A i \in 1..Len(calls) : calls[i].object # adapter
    /\ Len(DeviceQueue(adapter)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord("requestAdapter", p, "none", adapter, adapter, timeline))
    \* Step 3: "Issue the initialization steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, adapter,
          DeviceMsg("requestAdapter", "none", adapter, "adapter", p, adapter, "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Content timeline steps:
RequestDeviceCall(p, device, adapter, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(adapter) = "adapter"
    /\ ScriptTimelineOf(adapter) = timeline
    /\ ScriptKind(device) = "none"
    /\ device \notin backendDevices
    /\ \A i \in 1..Len(calls) : calls[i].device # device /\ calls[i].object # device
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord("requestDevice", p, device, adapter, "none", timeline))
    \* Step 4: "Issue the initialization steps to the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("requestDevice", device, "none", "device", p, adapter, "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Content timeline steps:
MapAsyncCall(p, device, buffer, mode, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptDeviceOf(buffer) = device
    /\ ScriptTimelineOf(device) = timeline
    /\ mode \in {"read", "write"}
    \* Step 2: "If this.mapState is not \"unmapped\":"
    \* Note: this action runs only the unmapped case; MapAsyncRejectedCall runs the rejected case.
    /\ MappingMode(buffer) = "none"
    /\ PendingMapFor(buffer) = "none"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 3: "Let p be a new Promise."
    /\ calls' = Append(calls, CallRecord("map", p, device, "none", buffer, timeline))
    \* Step 4: "Set this.[[pending_map]] to p."
    /\ scriptPendingMaps' =
          ({pair \in scriptPendingMaps : pair[1] # buffer} \cup {<<buffer, p, mode>>})
    \* Step 5: "Issue the validation steps on the Device timeline of this.[[device]]."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("mapAsync", device, buffer, "buffer", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptObjects, scriptKinds, scriptDevices,
                   scriptDeviceAdapter, scriptTimelines, scriptMappings,
                   scriptMappedViews, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Content timeline steps:
MapAsyncRejectedCall(p, device, buffer, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptDeviceOf(buffer) = device
    /\ ScriptTimelineOf(device) = timeline
    /\ (MappingMode(buffer) # "none" \/ PendingMapFor(buffer) # "none")
    /\ Len(DeviceQueue(device)) < QueueBound
    /\ calls' = Append(calls, CallRecord("map", p, device, "none", buffer, timeline))
    \* Step 2.1: "Issue the early-reject steps on the Device timeline of this.[[device]]."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("mapAsyncEarlyReject", device, "none", "device", "none", "none", "none", <<>>))
    \* Step 2.2: "Return a promise rejected with OperationError."
    /\ completedRequests' = completedRequests \cup {p}
    /\ settles' = Append(settles, p)
    /\ UNCHANGED <<scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, pendingDeviceTimelineEvents,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-getmappedrange>
\* Content timeline steps:
GetMappedRangeCall(buffer, timeline) ==
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptTimelineOf(buffer) = timeline
    /\ MappingMode(buffer) # "none"
    /\ PendingMapFor(buffer) = "none"
    /\ MappedViews(buffer) < QueueBound
    \* Step 6: "Append view to this.[[mapping]].views."
    /\ scriptMappedViews' = ReplaceValue(scriptMappedViews, buffer, MappedViews(buffer) + 1)
    /\ UNCHANGED <<calls, settles, scriptObjects, scriptKinds, scriptDevices,
                   scriptDeviceAdapter, scriptTimelines, scriptPendingMaps,
                   scriptMappings, timelineVars, backendVars, scopeVars,
                   requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Content timeline steps:
OnSubmittedWorkDoneCall(p, device, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord("workDone", p, device, "none", "none", timeline))
    \* Step 3: "Issue the synchronization steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("workDone", device, "none", "none", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Content timeline steps:
PipelineAsyncCall(kind, p, device, pipeline, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ ScriptKind(pipeline) = "none"
    /\ pipeline \notin backendDevices
    /\ \A i \in 1..Len(calls) : calls[i].object # pipeline
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord(kind, p, device, "none", pipeline, timeline))
    \* Step 3: "Issue the initialization steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg(IF kind = "computePipeline"
                    THEN "createComputePipelineAsync"
                    ELSE "createRenderPipelineAsync",
                   device, pipeline, kind, p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* Content timeline steps:
CreateComputePipelineAsyncCall(p, device, pipeline, timeline) ==
    PipelineAsyncCall("computePipeline", p, device, pipeline, timeline)

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Content timeline steps:
CreateRenderPipelineAsyncCall(p, device, pipeline, timeline) ==
    PipelineAsyncCall("renderPipeline", p, device, pipeline, timeline)

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Content timeline steps:
GetCompilationInfoCall(p, device, module, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptKind(module) = "shaderModule"
    /\ ScriptDeviceOf(module) = device
    /\ ScriptTimelineOf(device) = timeline
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord("compilationInfo", p, device, "none", module, timeline))
    \* Step 3: "Issue the synchronization steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("compilationInfo", device, module, "shaderModule", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Content timeline steps:
PopErrorScopeCall(p, device, timeline) ==
    /\ p \notin Called
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let promise be a new promise."
    /\ calls' = Append(calls, CallRecord("errorScope", p, device, "none", "none", timeline))
    \* Step 3: "Issue the check steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("popErrorScope", device, "none", "none", p, "none", "none", <<>>))
    /\ UNCHANGED <<settles, scriptVars, queueTimelineQueues, contentTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-create-a-new-webgpu-object>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
\* Content timeline steps:
CreateObject(object, device, kind, mappedAtCreation, timeline) ==
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ ScriptKind(object) = "none"
    /\ ~Owned(object)
    /\ object \notin backendDevices /\ object \notin backendAdapters
    /\ \A i \in 1..Len(calls) : calls[i].object # object
    /\ kind \in {"buffer", "texture", "querySet", "shaderModule", "sampler",
                 "textureView", "bindGroup", "bindGroupLayout", "pipelineLayout",
                 "computePipeline", "renderPipeline", "commandBuffer",
                 "renderBundle"}
    /\ mappedAtCreation => kind = "buffer"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Let object be a new instance of T."
    /\ scriptObjects' = scriptObjects \cup {object}
    /\ scriptKinds' = ReplaceValue(scriptKinds, object, kind)
    /\ scriptDevices' = ReplaceValue(scriptDevices, object, device)
    /\ scriptTimelines' = ReplaceValue(scriptTimelines, object, timeline)
    /\ scriptMappings' =
          IF mappedAtCreation
          THEN ReplaceValue(scriptMappings, object, "write")
          ELSE scriptMappings
    \* Step 5: "Issue the initialization steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("createObject", device, object, kind, "none", "none", "none",
                    << IF mappedAtCreation THEN "true" ELSE "false" >>))
    /\ UNCHANGED <<calls, settles, scriptDeviceAdapter, scriptPendingMaps,
                   scriptMappedViews, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* Content timeline steps:
ResolveObject(object, device, kind, timeline) ==
    LET message == HeadContent(timeline)
    IN
    /\ ContentQueue(timeline) # <<>>
    /\ message.type = "resolveObject"
    /\ message.object = object
    /\ message.device = device
    /\ message.objectKind = kind
    /\ message.request \in Called
    /\ CallKind(message.request) \in {"computePipeline", "renderPipeline"}
    /\ CallDevice(message.request) = device
    /\ CallTimeline(message.request) = timeline
    /\ message.request \notin completedRequests
    /\ message.request \notin Settled
    /\ kind \in {"computePipeline", "renderPipeline"}
    /\ KindOf(object) = kind
    /\ OwnerMatches(device, object)
    /\ ScriptKind(object) = "none"
    /\ contentTimelineQueues' = Dequeue(contentTimelineQueues, timeline)
    \* Step 1.1.1: "Resolve promise with pipeline."
    /\ scriptObjects' = scriptObjects \cup {object}
    /\ scriptKinds' = ReplaceValue(scriptKinds, object, kind)
    /\ scriptDevices' = ReplaceValue(scriptDevices, object, device)
    /\ scriptTimelines' = ReplaceValue(scriptTimelines, object, timeline)
    /\ completedRequests' = completedRequests \cup {message.request}
    /\ settles' = Append(settles, message.request)
    /\ UNCHANGED <<calls, scriptDeviceAdapter, scriptPendingMaps,
                   scriptMappings, scriptMappedViews, deviceTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars,
                   pendingDeviceTimelineEvents, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Content timeline steps:
AdapterCreated(request, adapter, timeline) ==
    LET message == HeadContent(timeline)
    IN
    /\ ContentQueue(timeline) # <<>>
    /\ message.type = "createAdapter"
    /\ message.request = request
    /\ message.object = adapter
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ CallTimeline(request) = timeline
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ adapter \in backendAdapters
    /\ ScriptKind(adapter) = "none"
    /\ contentTimelineQueues' = Dequeue(contentTimelineQueues, timeline)
    \* Step 1.1: "Resolve promise with a new GPUAdapter encapsulating adapter."
    /\ scriptObjects' = scriptObjects \cup {adapter}
    /\ scriptKinds' = ReplaceValue(scriptKinds, adapter, "adapter")
    /\ scriptTimelines' = ReplaceValue(scriptTimelines, adapter, timeline)
    /\ completedRequests' = completedRequests \cup {request}
    /\ settles' = Append(settles, request)
    /\ UNCHANGED <<calls, scriptDevices, scriptDeviceAdapter,
                   scriptPendingMaps, scriptMappings, scriptMappedViews,
                   deviceTimelineQueues, queueTimelineQueues, backendVars,
                   scopeVars, pendingDeviceTimelineEvents, lifecycleVars,
                   violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Content timeline steps:
DeviceCreated(request, device, queue, timeline) ==
    LET message == HeadContent(timeline)
        adapter == CallAdapter(request)
    IN
    /\ ContentQueue(timeline) # <<>>
    /\ message.type = "createDevice"
    /\ message.request = request
    /\ message.object = device
    /\ message.queue = queue
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ CallTimeline(request) = timeline
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ device \in backendDevices
    /\ BackendQueueDevice(queue) = device
    /\ ScriptKind(adapter) = "adapter"
    /\ ScriptKind(device) = "none"
    /\ ScriptKind(queue) = "none"
    /\ contentTimelineQueues' = Dequeue(contentTimelineQueues, timeline)
    \* Step 1: "Let gpuDevice be a new GPUDevice instance."
    /\ scriptObjects' = scriptObjects \cup {device, queue}
    /\ scriptKinds' = ReplaceValue(ReplaceValue(scriptKinds, device, "device"),
                                   queue, "queue")
    \* Step 2: "Set gpuDevice.[[device]] to device."
    /\ scriptDevices' = ReplaceValue(ReplaceValue(scriptDevices, queue, device),
                                     device, device)
    \* Step 3: "Set device.[[content device]] to gpuDevice."
    /\ scriptDeviceAdapter' = ReplaceValue(scriptDeviceAdapter, device, adapter)
    /\ scriptTimelines' = ReplaceValue(ReplaceValue(scriptTimelines, device, timeline),
                                       queue, timeline)
    /\ completedRequests' = completedRequests \cup {request}
    /\ settles' = Append(settles, request)
    /\ UNCHANGED <<calls, scriptPendingMaps, scriptMappings,
                   scriptMappedViews, deviceTimelineQueues, queueTimelineQueues,
                   backendVars, scopeVars, pendingDeviceTimelineEvents,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Content timeline steps:
BufferUnmapCall(buffer, timeline) ==
    LET device == ScriptDeviceOf(buffer)
        pending == PendingMapFor(buffer)
        \* Step 2: "If this.[[mapping]] is null:"
        mode == MappingMode(buffer)
        \* Step 4: "Let bufferUpdate be null."
        \* Step 5: "If this.[[mapping]].mode contains WRITE:"
        effectiveMode == IF pending = "none" /\ mode = "none" THEN "write" ELSE mode
        bufferUpdate == effectiveMode = "write"
    IN
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptTimelineOf(buffer) = timeline
    /\ device # "none"
    \* Step 1: "If this.[[pending_map]] is not null:"
    \* Step 1.1: "Reject this.[[pending_map]] with an AbortError."
    /\ settles' = IF pending = "none" THEN settles ELSE Append(settles, pending)
    \* Step 1.2: "Set this.[[pending_map]] to null."
    /\ scriptPendingMaps' = {pair \in scriptPendingMaps : pair[1] # buffer}
    \* Note: a cancellation message already enqueued for the pending map is
    \* dropped, because its content timeline steps see [[pending_map]] # p.
    /\ contentTimelineQueues' =
          IF pending = "none" THEN contentTimelineQueues
          ELSE ReplaceValue(contentTimelineQueues, CallTimeline(pending),
                 SelectSeq(ContentQueue(CallTimeline(pending)),
                   LAMBDA message : ~(message.type = "resolveRequest"
                                      /\ message.request = pending)))
    \* Step 3: "For each ArrayBuffer ab in this.[[mapping]].views:"
    /\ scriptMappedViews' = ReplaceValue(scriptMappedViews, buffer, 0)
    \* Step 6: "Set this.[[mapping]] to null."
    /\ scriptMappings' = {pair \in scriptMappings : pair[1] # buffer}
    \* Step 7: "Issue the subsequent steps on the Device timeline of this.[[device]]."
    \* Note: When mapping is null but pending_map was rejected, the code still issues step 7 to cancel the wgpu map; the model follows the code. When both are absent step 2 returns without a device-timeline message.
    /\ \/ (/\ (MappingMode(buffer) # "none" \/ pending # "none")
           /\ Len(DeviceQueue(device)) < QueueBound
           /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
                 DeviceMsg("unmap", "none", buffer, "buffer", "none", "none", "none",
                           << IF bufferUpdate THEN "write" ELSE "none" >>)))
       \/ (/\ MappingMode(buffer) = "none" /\ pending = "none"
           /\ deviceTimelineQueues' = deviceTimelineQueues)
    /\ UNCHANGED <<calls, scriptObjects, scriptKinds, scriptDevices,
                   scriptDeviceAdapter, scriptTimelines, queueTimelineQueues,
                   backendVars, scopeVars, requestVars, lifecycleVars,
                   violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* Content timeline steps:
BufferDestroyCall(buffer, timeline) ==
    LET device == ScriptDeviceOf(buffer)
    IN
    /\ ScriptKind(buffer) = "buffer"
    /\ ScriptTimelineOf(buffer) = timeline
    /\ device # "none"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Issue the subsequent steps on the Device timeline of this.[[device]]."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("destroyBuffer", "none", buffer, "buffer", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* Content timeline steps:
TextureDestroyCall(texture, timeline) ==
    LET device == ScriptDeviceOf(texture)
    IN
    /\ ScriptKind(texture) = "texture"
    /\ ScriptTimelineOf(texture) = timeline
    /\ device # "none"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 1: "Issue the subsequent steps on the device timeline."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("destroyTexture", "none", texture, "texture", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Content timeline steps:
QuerySetDestroyCall(querySet, timeline) ==
    LET device == ScriptDeviceOf(querySet)
    IN
    /\ ScriptKind(querySet) = "querySet"
    /\ ScriptTimelineOf(querySet) = timeline
    /\ device # "none"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 1: "Issue the subsequent steps on the device timeline."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("destroyQuerySet", "none", querySet, "querySet", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-destroy>
\* Content timeline steps:
DeviceDestroyCall(device, timeline) ==
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 2: "Issue the subsequent steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("destroyDevice", device, device, "device", "none", "none", "none", <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
\* Content timeline steps:
PushErrorScopeCall(device, filter, timeline) ==
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ filter \in {"validation", "out-of-memory", "internal"}
    /\ Len(DeviceQueue(device)) < QueueBound
    /\ Len(StackOf(device))
         + Len(SelectSeq(DeviceQueue(device), LAMBDA msg : msg.type = "pushErrorScope"))
         < QueueBound
    \* Step 1: "Issue the subsequent steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("pushErrorScope", device, "none", "none", "none", "none", "none", <<filter>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Content timeline steps:
QueueSubmitCall(queue, cbs, timeline) ==
    LET device == ScriptDeviceOf(queue)
    IN
    /\ ScriptKind(queue) = "queue"
    /\ ScriptTimelineOf(queue) = timeline
    /\ device # "none"
    /\ \A cb \in Range(cbs) : ScriptKind(cb) = "commandBuffer"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 1: "Issue the subsequent steps on the Device timeline of this:"
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("submit", device, queue, "queue", "none",
                    "none", queue, cbs))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Content timeline steps:
QueueWriteBufferCall(queue, buffer, timeline) ==
    LET device == ScriptDeviceOf(queue)
    IN
    /\ ScriptKind(queue) = "queue"
    /\ ScriptTimelineOf(queue) = timeline
    /\ device # "none"
    /\ ScriptKind(buffer) = "buffer"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 7: "Issue the subsequent steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("writeBuffer", device, buffer, "buffer", "none",
                    "none", queue, <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Content timeline steps:
QueueWriteTextureCall(queue, texture, timeline) ==
    LET device == ScriptDeviceOf(queue)
    IN
    /\ ScriptKind(queue) = "queue"
    /\ ScriptTimelineOf(queue) = timeline
    /\ device # "none"
    /\ ScriptKind(texture) = "texture"
    /\ Len(DeviceQueue(device)) < QueueBound
    \* Step 4: "Issue the subsequent steps on the Device timeline of this."
    /\ deviceTimelineQueues' = Enqueue(deviceTimelineQueues, device,
          DeviceMsg("writeTexture", device, texture, "texture",
                    "none", "none", queue, <<>>))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, scopeVars, requestVars,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#promise-ordering>
\* Content timeline steps:
Settle(p, outcome, timeline) ==
    LET head == HeadContent(timeline)
        messageForP ==
          ContentQueue(timeline) # <<>>
          /\ head.type = "resolveRequest"
          /\ head.request = p
        hasMessage == messageForP /\ head.outcome = outcome
        fromMessage == hasMessage /\ p \notin completedRequests
        fromCompleted == p \in completedRequests /\ ~messageForP
    IN
    /\ p \in Called
    /\ CallTimeline(p) = timeline
    /\ p \notin Settled
    /\ outcome \in {"resolved", "rejected"}
    \* Note: content settles a map only from a completion message; a
    \* cancelled map is settled by BufferUnmapCall, which rejects the
    \* pending map directly as unmap() step 1.1 does.
    \* Note: the message consumed here names the algorithm whose content
    \* timeline resolution steps run (for example the map success steps issued
    \* by MapComplete step 2.4, or the map failure steps issued by step 2.1).
    /\ (fromMessage \/ fromCompleted)
    /\ contentTimelineQueues' =
          IF fromMessage THEN Dequeue(contentTimelineQueues, timeline)
          ELSE contentTimelineQueues
    /\ completedRequests' =
          IF fromCompleted THEN completedRequests ELSE completedRequests \cup {p}
    /\ settles' = Append(settles, p)
    /\ scriptPendingMaps' = {pair \in scriptPendingMaps : pair[2] # p}
    /\ scriptMappings' =
          IF fromMessage /\ head.outcome = "resolved"
             /\ CallKind(p) = "map"
          THEN ReplaceValue(scriptMappings, CallObject(p), PendingMapMode(p))
          ELSE scriptMappings
    /\ UNCHANGED <<calls, scriptObjects, scriptKinds, scriptDevices,
                   scriptDeviceAdapter, scriptTimelines, scriptMappedViews,
                   deviceTimelineQueues, queueTimelineQueues, backendVars,
                   scopeVars, pendingDeviceTimelineEvents, lifecycleVars,
                   violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#lose-the-device>
\* Content timeline steps:
DeviceLostResolved(device, reason, timeline) ==
    LET message == HeadContent(timeline)
    IN
    /\ ContentQueue(timeline) # <<>>
    /\ message.type = "deviceLost"
    /\ message.device = device
    /\ message.outcome = reason
    /\ device \in lost
    /\ device \notin lostResolved
    /\ ScriptKind(device) = "device"
    /\ ScriptTimelineOf(device) = timeline
    /\ contentTimelineQueues' = Dequeue(contentTimelineQueues, timeline)
    \* Step 2.1: "Resolve device.lost with a new GPUDeviceLostInfo"
    /\ lostResolved' = lostResolved \cup {device}
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars, requestVars,
                   usageScopes, usageScopeResults, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Content timeline steps:
UncapturedError(device, kind, timeline) ==
    LET message == HeadContent(timeline)
        pending == PendingOf(device)
    IN
    /\ ContentQueue(timeline) # <<>>
    /\ message.type = "uncapturedError"
    /\ message.device = device
    /\ message.objectKind = kind
    /\ ScriptTimelineOf(device) = timeline
    /\ pending # <<>>
    /\ pending[1] = kind
    /\ contentTimelineQueues' = Dequeue(contentTimelineQueues, timeline)
    \* Step 1.1: "Fire a GPUUncapturedErrorEvent named"
    /\ uncapturedPending' = ReplaceValue(uncapturedPending, device, Tail(pending))
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendVars, errorScopes, violationVars,
                   requestVars, lifecycleVars, waitVars>>

---------------------------------------------------------------------------
\* Device timeline: messages from content.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Device timeline steps:
RequestAdapterDevice(request, adapter) ==
    LET message == HeadDevice(adapter)
    IN
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ CallAdapter(request) = adapter
    /\ DeviceQueue(adapter) # <<>>
    /\ message.type = "requestAdapter"
    /\ message.request = request
    /\ message.object = adapter
    /\ request \notin pendingDeviceTimelineEvents
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, adapter)
    \* Step 3: "Set adapter to either:"
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \cup {request}
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars, completedRequests,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Device timeline steps:
RequestDeviceDevice(request, adapter, device, queue) ==
    LET message == HeadDevice(device)
    IN
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ CallDevice(request) = device
    /\ CallAdapter(request) = adapter
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "requestDevice"
    /\ message.request = request
    /\ message.device = device
    /\ message.adapter = adapter
    /\ adapter \in backendAdapters
    /\ AdapterStateOf(adapter) = "valid"
    /\ device # queue
    /\ ScriptKind(queue) = "none"
    /\ request \notin pendingDeviceTimelineEvents
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 3.4: "Let device be the result of creating a new device from adapter with descriptor."
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \cup {request}
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars, completedRequests,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Device timeline steps:
OnSubmittedWorkDoneDevice(request, device) ==
    LET message == HeadDevice(device)
        queueId == QueueOfDevice(device)
        timeline == CallTimeline(request)
    IN
    /\ request \in Called /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "workDone"
    /\ message.request = request
    /\ message.device = device
    /\ IsBackendDevice(device)
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    /\ IF device \notin lost
       THEN \* Step 1: "Let event occur upon the completion of all currently-enqueued operations."
            /\ queueId # "none"
            /\ ~WaitActive(request)
            /\ waits' = waits \cup {WaitRecord(request, "workDone", device, queueId,
                                                "none", QueueLastJob(queueId),
                                                QueueLastJob(queueId), 0)}
            /\ UNCHANGED <<contentTimelineQueues, queueTimelineQueues>>
       ELSE \* Step 2: "Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline."
            \* <https://www.w3.org/TR/webgpu/#promise-ordering>
            /\ EarlierWorkDoneEnded(request, device)
            /\ EarlierPendingMapWaits(request, device)
            /\ Len(ContentQueue(timeline)) < QueueBound
            \* Step 1: "Resolve promise."
            /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline,
                  ContentMsg("resolveRequest", request, "none", device, "none",
                             "none", "resolved"))
            /\ UNCHANGED <<queueTimelineQueues, waits>>
    /\ UNCHANGED <<calls, settles, scriptVars, backendVars, scopeVars,
                   requestVars, lifecycleVars, violationVars,
                   queueLastJob, queueExecuted, lastBufferUse, ran, mapSuccesses>>

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Device timeline steps:
GetCompilationInfoDevice(request, device, module) ==
    LET message == HeadDevice(device)
        timeline == CallTimeline(request)
    IN
    /\ request \in Called /\ CallKind(request) = "compilationInfo"
    /\ CallDevice(request) = device
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "compilationInfo"
    /\ message.request = request
    /\ message.device = device
    /\ message.object = module
    /\ IsBackendDevice(device)
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 1: "Let event occur upon the (successful or unsuccessful) completion of"
    /\ IF device \notin lost
       THEN /\ request \notin pendingDeviceTimelineEvents
            /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \cup {request}
            /\ UNCHANGED <<contentTimelineQueues, queueTimelineQueues, waitVars>>
       ELSE \* Step 2: "Listen for timeline event event on this.[[device]], handled by the subsequent steps on contentTimeline."
            /\ Len(ContentQueue(timeline)) < QueueBound
            \* Step 4: "Resolve promise with info."
            /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline,
                  ContentMsg("resolveRequest", request, "none", device, "none",
                             "none", "resolved"))
            /\ UNCHANGED <<queueTimelineQueues, pendingDeviceTimelineEvents, waitVars>>
    /\ UNCHANGED <<calls, settles, scriptVars, backendVars, scopeVars,
                   completedRequests, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Device timeline steps:
UnmapDevice(buffer) ==
    LET device == ScriptDeviceOf(buffer)
        message == HeadDevice(device)
        queueId == QueueOfDevice(device)
        bufferUpdate == message.args[1] = "write"
        jobNumber == QueueLastJob(queueId) + 1
        queueJob == QueueJob("unmapWrite", jobNumber, device, buffer, queueId, <<>>)
        waitsAfterCancel == {wait \in waits : ~(wait.kind = "map" /\ wait.object = buffer)}
    IN
    /\ ScriptKind(buffer) = "buffer"
    /\ device # "none"
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "unmap"
    /\ message.object = buffer
    \* Step 1: "If any of the following conditions are unsatisfied, return."
    /\ Owned(buffer) /\ KindOf(buffer) = "buffer"
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Note: the cancelled map's callback emits no trace event, so the map
    \* wait ends here.
    /\ waits' = waitsAfterCancel
    \* Note: content sends the device steps to cancel a pending map even when
    \* map validation failed and the buffer never became unavailable. The
    \* cancel path consumes that message without step 2's unavailable assertion.
    /\ \/ /\ buffer \in unavailable
          \* Step 2: "Assert this.[[internal state]] is \"unavailable\"."
          /\ IF bufferUpdate
             THEN \* Step 3: "If bufferUpdate is not null:"
                  \* Step 3.1: "Issue the following steps on the Queue timeline of this.[[device]].queue:"
                  /\ queueId # "none"
                  /\ Len(QueueTimeline(queueId)) < QueueBound
                  /\ QueueLastJob(queueId) < QueueBound
                  /\ queueTimelineQueues' = Enqueue(queueTimelineQueues, queueId, queueJob)
                  /\ queueLastJob' = ReplaceValue(queueLastJob, queueId, jobNumber)
                  /\ lastBufferUse' = SetLastUses(lastBufferUse, {buffer}, jobNumber)
                  /\ UNCHANGED <<queueExecuted, ran, mapSuccesses>>
             ELSE UNCHANGED <<queueTimelineQueues, queueLastJob, lastBufferUse,
                                queueExecuted, ran, mapSuccesses>>
          \* Step 4: "Set this.[[internal state]] to \"available\"."
          /\ unavailable' = unavailable \ {buffer}
       \/ /\ buffer \notin unavailable
          /\ ~bufferUpdate
          /\ UNCHANGED <<queueTimelineQueues, unavailable, queueLastJob,
                             lastBufferUse, queueExecuted, ran, mapSuccesses>>
    /\ UNCHANGED <<calls, settles, scriptVars, contentTimelineQueues,
                   adapterVars, deviceVars, owners, kinds, invalid, lost,
                   dependencies, destroyed, commandBuffers, scopeVars,
                   requestVars, lifecycleVars, violationVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Device timeline steps:
Submit(device, cbs, errored) ==
    LET message == HeadDevice(device)
        queueId == message.queue
        cbSet == Range(cbs)
        unique == IsUnique(cbs)
        invalidTarget == \E cb \in cbSet : Tainted(device, {cb})
        unavailableUsed == SubmitUnavailable(device, cbs)
        isLost == device \in lost
        jobNumber == QueueLastJob(queueId) + 1
        queueJob == QueueJob("submit", jobNumber, device, "none", queueId, cbs)
        errorEffect == ErrorEffect(device, errored)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "submit"
    /\ message.device = device
    /\ message.args = cbs
    /\ IsBackendQueue(queueId)
    /\ BackendQueueDevice(queueId) = device
    /\ ErrorEffectFits(device, errored, 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    \* Step 1: "If any of the following requirements are unmet, generate a validation error, invalidate each GPUCommandBuffer in commandBuffers and return."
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
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 3: "Issue the subsequent steps on the Queue timeline of this:"
    /\ IF ~errored /\ ~isLost /\ Len(cbs) > 0
          /\ Len(QueueTimeline(queueId)) < QueueBound
          /\ QueueLastJob(queueId) < QueueBound
       THEN /\ queueTimelineQueues' = Enqueue(queueTimelineQueues, queueId, queueJob)
            /\ queueLastJob' = ReplaceValue(queueLastJob, queueId, jobNumber)
            /\ lastBufferUse' = SetLastUses(lastBufferUse, JobBuffers(cbs), jobNumber)
            /\ UNCHANGED <<queueExecuted, ran, waits, mapSuccesses>>
       ELSE UNCHANGED <<queueTimelineQueues, queueLastJob, lastBufferUse,
                          queueExecuted, ran, waits, mapSuccesses>>
    /\ UNCHANGED <<calls, settles, scriptVars, adapterVars, deviceVars,
                   owners, kinds, lost, dependencies, unavailable, destroyed,
                   commandBuffers, requestVars, lifecycleVars,
                   acceptedQueueState, stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Device timeline steps:
WriteBuffer(device, buffer, errored) ==
    LET message == HeadDevice(device)
        queueId == message.queue
        jobNumber == QueueLastJob(queueId) + 1
        queueJob == QueueJob("writeBuffer", jobNumber, device, buffer, queueId, <<>>)
        errorEffect == ErrorEffect(device, errored /\ device \notin lost)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "writeBuffer"
    /\ message.device = device
    /\ message.object = buffer
    /\ IsBackendQueue(queueId)
    /\ BackendQueueDevice(queueId) = device
    /\ ErrorEffectFits(device, errored /\ device \notin lost, 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    \* Step 1: "If any of the following conditions are unsatisfied, generate a validation error and return."
    /\ acceptedInvalid' =
          IF Tainted(device, {buffer}) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {buffer} ELSE acceptedInvalid
    /\ acceptedQueueState' =
          IF ~BufferStateOk(device, buffer) /\ ~errored /\ device \notin lost
          THEN acceptedQueueState \cup {buffer} ELSE acceptedQueueState
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ invalid' = IF ~errored /\ device \notin lost THEN invalid \ {buffer} ELSE invalid
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 2: "Issue the subsequent steps on the Queue timeline of this."
    /\ IF ~errored /\ device \notin lost
          /\ Len(QueueTimeline(queueId)) < QueueBound
          /\ QueueLastJob(queueId) < QueueBound
       THEN /\ queueTimelineQueues' = Enqueue(queueTimelineQueues, queueId, queueJob)
            /\ queueLastJob' = ReplaceValue(queueLastJob, queueId, jobNumber)
            /\ lastBufferUse' = SetLastUses(lastBufferUse, {buffer}, jobNumber)
            /\ UNCHANGED <<queueExecuted, ran, waits, mapSuccesses>>
       ELSE UNCHANGED <<queueTimelineQueues, queueLastJob, lastBufferUse,
                          queueExecuted, ran, waits, mapSuccesses>>
    /\ UNCHANGED <<calls, settles, scriptVars, adapterVars, deviceVars,
                   owners, kinds, lost, dependencies, unavailable, destroyed,
                   commandBuffers, requestVars, lifecycleVars,
                   acceptedDuplicate, acceptedUnusable, stateViolations,
                   scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Device timeline steps:
WriteTexture(device, texture, errored) ==
    LET message == HeadDevice(device)
        queueId == message.queue
        jobNumber == QueueLastJob(queueId) + 1
        queueJob == QueueJob("writeTexture", jobNumber, device, texture, queueId, <<>>)
        errorEffect == ErrorEffect(device, errored /\ device \notin lost)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "writeTexture"
    /\ message.device = device
    /\ message.object = texture
    /\ IsBackendQueue(queueId)
    /\ BackendQueueDevice(queueId) = device
    /\ ErrorEffectFits(device, errored /\ device \notin lost, 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    /\ acceptedInvalid' =
          IF Tainted(device, {texture}) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {texture} ELSE acceptedInvalid
    \* Step 3: "destination.texture.[[destroyed]] is false."
    /\ acceptedQueueState' =
          IF ~TextureStateOk(device, texture) /\ ~errored /\ device \notin lost
          THEN acceptedQueueState \cup {texture} ELSE acceptedQueueState
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ invalid' = IF ~errored /\ device \notin lost THEN invalid \ {texture} ELSE invalid
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 4: "Issue the subsequent steps on the Queue timeline of this."
    /\ IF ~errored /\ device \notin lost
          /\ Len(QueueTimeline(queueId)) < QueueBound
          /\ QueueLastJob(queueId) < QueueBound
       THEN /\ queueTimelineQueues' = Enqueue(queueTimelineQueues, queueId, queueJob)
            /\ queueLastJob' = ReplaceValue(queueLastJob, queueId, jobNumber)
            /\ UNCHANGED <<lastBufferUse, queueExecuted, ran, waits, mapSuccesses>>
       ELSE UNCHANGED <<queueTimelineQueues, queueLastJob, lastBufferUse,
                          queueExecuted, ran, waits, mapSuccesses>>
    /\ UNCHANGED <<calls, settles, scriptVars, adapterVars, deviceVars,
                   owners, kinds, lost, dependencies, unavailable, destroyed,
                   commandBuffers, requestVars, lifecycleVars,
                   acceptedDuplicate, acceptedUnusable, stateViolations,
                   scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline early-reject steps:
MapAsyncEarlyReject(device) ==
    LET message == HeadDevice(device)
        errorEffect == GenerateValidationErrorEffect(device)
        errorQueued == errorEffect.contentTimelineQueues # contentTimelineQueues
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "mapAsyncEarlyReject"
    /\ message.device = device
    /\ IsBackendDevice(device)
    /\ device \notin lost
    /\ ~errorQueued \/ Len(ContentQueue(ScriptTimelineOf(device))) < QueueBound
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 1: "Generate a validation error."
    \* Step 2: "Return."
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   backendVars, requestVars, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline validation steps:
MapAsyncDevice(device, buffer, errored) ==
    LET message == HeadDevice(device)
        request == message.request
        queueId == QueueOfDevice(device)
        timeline == CallTimeline(request)
        isLost == device \in lost
        lastUse == LastBufferUse(buffer)
        lastAppended == QueueLastJob(queueId)
        errorBranch == errored \/ isLost
        rejects == errorBranch
                   /\ request \notin completedRequests /\ request \notin Settled
        errorEffect == ErrorEffect(device, errored /\ ~isLost)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "mapAsync"
    /\ message.device = device
    /\ message.object = buffer
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ ErrorEffectFits(device, errored /\ ~isLost, IF rejects THEN 1 ELSE 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ acceptedInvalid' =
          IF Tainted(device, {buffer}) /\ ~errored /\ ~isLost
          THEN acceptedInvalid \cup {buffer} ELSE acceptedInvalid
    \* Step 3: "If any of the following conditions are unsatisfied:"
    /\ acceptedQueueState' =
          IF ~BufferStateOk(device, buffer) /\ ~errored /\ ~isLost
          THEN acceptedQueueState \cup {buffer} ELSE acceptedQueueState
    /\ lostViolations' =
          IF isLost /\ errored THEN lostViolations \cup {device} ELSE lostViolations
    /\ invalid' = IF ~errored /\ ~isLost THEN invalid \ {buffer} ELSE invalid
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    /\ IF ~errored /\ ~isLost
       THEN \* Step 4: "Set this.[[internal state]] to \"unavailable\"."
            /\ queueId # "none"
            /\ ~WaitActive(request)
            /\ unavailable' = unavailable \cup {buffer}
            \* Step 5: "When either of the following events occur"
            /\ waits' = waits \cup {WaitRecord(request, "map", device, queueId,
                                               buffer, lastUse, lastAppended, lastUse)}
            /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
            /\ UNCHANGED <<queueTimelineQueues, queueLastJob, queueExecuted,
                             lastBufferUse, ran, mapSuccesses>>
       ELSE \* Step 2: "If any of the following conditions are unsatisfied:"
            \* Step 2.1: "Set deviceLost to true."
            \* Step 2.2: "Issue the map failure steps on contentTimeline."
            \* Step 2.3: "Return."
            \* Note: isLost selects the Step 2 failure.
            \* Step 3: "If any of the following conditions are unsatisfied:"
            \* Step 3.1: "Set deviceLost to false."
            \* Step 3.2: "Issue the map failure steps on contentTimeline."
            \* Step 3.3: "Generate a validation error."
            \* Step 3.4: "Return."
            \* Note: errored selects the Step 3 failure.
            /\ unavailable' = unavailable
            /\ UNCHANGED <<waits, queueTimelineQueues, queueLastJob,
                             queueExecuted, lastBufferUse, ran, mapSuccesses>>
            /\ IF rejects
               THEN /\ Len(ContentQueue(timeline)) < QueueBound
                    /\ contentTimelineQueues' = Enqueue(errorEffect.contentTimelineQueues,
                          timeline,
                          ContentMsg("resolveRequest", request, "none", device, "none",
                                     "none", "rejected"))
               ELSE /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, adapterVars, deviceVars, owners,
                   kinds, lost, dependencies, destroyed, commandBuffers,
                   requestVars, lifecycleVars, acceptedDuplicate,
                   acceptedUnusable, stateViolations, scopeViolations>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-pusherrorscope>
\* Device timeline steps:
PushErrorScope(device, filter) ==
    LET message == HeadDevice(device)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "pushErrorScope"
    /\ message.device = device
    /\ filter \in {"validation", "out-of-memory", "internal"}
    /\ message.args[1] = filter
    \* Note: the model bounds the error scope stack by QueueBound.
    /\ Len(StackOf(device)) < QueueBound
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 1: "Let scope be a new GPU error scope."
    \* Step 2: "Set scope.[[filter]] to filter."
    \* Step 3: "Push scope onto this.[[errorScopeStack]]."
    /\ errorScopes' =
          ReplaceValue(errorScopes, device,
            Append(StackOf(device), [filter |-> filter, errors |-> {}]))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, backendVars, uncapturedPending,
                   violationVars, requestVars, lifecycleVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#invalidity>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>
\* Device timeline steps:
Create(object, device, deps, errored, kind) ==
    LET message == HeadDevice(device)
        async == message.type \in {"createComputePipelineAsync",
                                   "createRenderPipelineAsync"}
        mappedAtCreation == message.type = "createObject"
                             /\ message.args = <<"true">>
        invalidObject == errored \/ Tainted(device, deps) \/ device \in lost
        errorEffect == ErrorEffect(device, errored /\ ~async)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ ErrorEffectFits(device, errored /\ ~async, 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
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
    /\ invalid' = IF invalidObject THEN invalid \cup {object} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(device, deps) /\ ~errored /\ device \notin lost
          THEN acceptedInvalid \cup {object} ELSE acceptedInvalid
    /\ lostViolations' =
          IF device \in lost /\ errored THEN lostViolations \cup {object} ELSE lostViolations
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>: "If descriptor.mappedAtCreation is true:"
    \* Step 1.1 of <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>: "Set b.[[internal state]] to \"unavailable\"."
    \* Step 1.2 of <https://www.w3.org/TR/webgpu/#dom-gpudevice-createbuffer>: "Set b.[[internal state]] to \"available\"."
    \* Note: "available" is the absence of the buffer from `unavailable`; a failed or tainted creation returns before setting the state.
    /\ IF kind = "buffer" /\ ~invalidObject
       THEN unavailable' = IF mappedAtCreation
                          THEN unavailable \cup {object}
                          ELSE unavailable
       ELSE unavailable' = unavailable
    /\ IF async
       THEN \* Step 2: "Let event occur upon the (successful or unsuccessful) completion of pipeline creation for pipeline."
            /\ message.request \notin pendingDeviceTimelineEvents
            /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \cup {message.request}
            /\ UNCHANGED <<queueTimelineQueues, waitVars>>
       ELSE /\ UNCHANGED <<queueTimelineQueues, pendingDeviceTimelineEvents, waitVars>>
    /\ UNCHANGED <<calls, settles, scriptVars, adapterVars, deviceVars,
                   lost, destroyed, commandBuffers, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, completedRequests, lifecycleVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpucommandencoder-finish>
\* Device timeline steps:
Finish(object, device, deps, errored, kind) ==
    LET message == HeadDevice(device)
        errorEffect == ErrorEffect(device, errored)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "createObject"
    /\ message.object = object
    /\ message.device = device
    /\ message.objectKind = "commandBuffer"
    /\ IsBackendDevice(device)
    /\ ~Owned(object) /\ object \notin commandBuffers
    /\ ErrorEffectFits(device, errored, 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    \* Step 2: "Set this.[[state]] to "ended"."
    /\ owners' = owners \cup {<<object, device>>}
    /\ kinds' = ReplaceValue(kinds, object, kind)
    \* Step 4: "Set commandBuffer.[[command_list]] to this.[[commands]]."
    \* Step 5: "Set commandBuffer.[[used_bind_groups]] to this.[[used_bind_groups]]."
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
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   adapterVars, deviceVars, lost, unavailable, destroyed,
                   acceptedDuplicate, acceptedUnusable, acceptedQueueState,
                   stateViolations, scopeViolations, requestVars, lifecycleVars,
                   waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Device timeline steps:
PopErrorScope(device, result, request) ==
    LET message == HeadDevice(device)
        stack == StackOf(device)
        isLost == device \in lost
        \* Step 1: "If this is lost:"
        \* Step 2: "If any of the following requirements are unmet..."
        \* Step 3: "Let scope be the result of popping an item off of this.[[errorScopeStack]]."
        \* Step 4: "Let error be any one of the items in scope.[[errors]], or null if there are none."
        top == IF Len(stack) > 0
               THEN stack[Len(stack)]
               ELSE [filter |-> "none", errors |-> {}]
        resultOk ==
          IF isLost THEN result = "null"
          ELSE IF Len(stack) = 0 THEN result = "operation-error"
          ELSE IF top.errors = {} THEN result = "null"
          ELSE result \in top.errors
        timeline == CallTimeline(request)
    IN
    /\ DeviceQueue(device) # <<>>
    /\ message.type = "popErrorScope"
    /\ message.request = request
    /\ message.device = device
    /\ request \in Called
    /\ CallKind(request) = "errorScope"
    /\ CallDevice(request) = device
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 1.1: "Issue the following steps on contentTimeline:"
    \* Step 2: "Then issue the following steps on contentTimeline and return:"
    \* Step 5: "At an unspecified point now or in the future, issue the subsequent steps on contentTimeline."
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline,
          ContentMsg("resolveRequest", request, "none", device, "none", "none",
                     IF result = "operation-error" THEN "rejected" ELSE "resolved"))
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    /\ scopeViolations' =
          IF resultOk THEN scopeViolations
          ELSE scopeViolations \cup {<<device, "pop">>}
    /\ errorScopes' =
          IF isLost \/ Len(stack) = 0 THEN errorScopes
          ELSE ReplaceValue(errorScopes, device, RemoveLast(stack))
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   backendVars, uncapturedPending,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, lostViolations,
                   requestVars, lifecycleVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Device timeline steps:
DestroyObject(object) ==
    LET device == ScriptDeviceOf(object)
        message == HeadDevice(device)
    IN
    /\ device # "none"
    /\ DeviceQueue(device) # <<>>
    /\ message.type \in {"destroyBuffer", "destroyTexture", "destroyQuerySet"}
    /\ message.object = object
    /\ Owned(object)
    /\ KindOf(object) = message.objectKind
    /\ KindOf(object) \in {"buffer", "texture", "querySet"}
    /\ object \notin destroyed
    /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>: "Set this.[[internal state]] to "destroyed"."
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>: "Set this.[[destroyed]] to true."
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>: "Set this.[[destroyed]] to true."
    /\ destroyed' = destroyed \cup {object}
    /\ unavailable' = unavailable \ {object}
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   contentTimelineQueues, adapterVars, deviceVars, owners,
                   kinds, invalid, lost, dependencies, commandBuffers,
                   scopeVars, acceptedInvalid, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, lostViolations, requestVars,
                   lifecycleVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#lose-the-device>
\* Device timeline steps:
LoseDevice(device, reason) ==
    LET timeline == ScriptTimelineOf(device)
        lostPending == {request \in pendingDeviceTimelineEvents :
                          CallKind(request) = "compilationInfo"
                          /\ CallDevice(request) = device}
        deviceLostMessage ==
          ContentMsg("deviceLost", "none", "none", device, "none", "device", reason)
        lostMessages == <<deviceLostMessage>>
                          \o LostPendingDeviceTimelineMessages(lostPending)
    IN
    /\ device \notin lost
    /\ IsBackendDevice(device)
    /\ \/ /\ reason = "destroyed"
          /\ DeviceQueue(device) # <<>>
          /\ HeadDevice(device).type = "destroyDevice"
          /\ HeadDevice(device).device = device
          /\ deviceTimelineQueues' = Dequeue(deviceTimelineQueues, device)
       \/ /\ reason = "unknown"
          /\ deviceTimelineQueues' = deviceTimelineQueues
    \* Step 1: "Invalidate device."
    /\ lost' = lost \cup {device}
    /\ invalid' = invalid \cup {device}
    \* Step 3: "Complete any outstanding steps that are waiting until device becomes lost."
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \ lostPending
    \* Step 2: "Issue the following steps on the content timeline of device.[[content device]]:"
    /\ IF timeline # "none"
       THEN /\ Len(ContentQueue(timeline)) + Len(lostMessages) <= QueueBound
            /\ contentTimelineQueues' =
                  ReplaceValue(contentTimelineQueues, timeline,
                    ContentQueue(timeline) \o lostMessages)
       ELSE UNCHANGED contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, queueTimelineQueues,
                   queueLastJob, queueExecuted, lastBufferUse, waits, ran,
                   mapSuccesses, adapterVars, deviceVars, owners, kinds,
                   dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, acceptedInvalid, acceptedDuplicate,
                   acceptedUnusable, acceptedQueueState, stateViolations,
                   scopeViolations, lostViolations, completedRequests,
                   lifecycleVars>>


---------------------------------------------------------------------------
\* Device timeline: asynchronous wgpu continuations.

\* <https://www.w3.org/TR/webgpu/#dom-gpu-requestadapter>
\* Device timeline steps:
AdapterReady(request, adapter, outcome) ==
    LET timeline == CallTimeline(request)
        message ==
          IF outcome = "adapter"
          THEN \* Step 4: "Issue the resolution steps on contentTimeline."
               ContentMsg("createAdapter", request, adapter, "none", "none",
                          "adapter", "resolved")
          ELSE \* Step 1.2: "Let adapter be null, issue the resolution steps on contentTimeline, and return."
               ContentMsg("resolveRequest", request, "none", "none", "none",
                          "adapter", "resolved")
    IN
    /\ request \in Called /\ CallKind(request) = "requestAdapter"
    /\ CallAdapter(request) = adapter
    /\ request \in pendingDeviceTimelineEvents
    \* Step 3: "Set adapter to either:"
    /\ outcome \in {"adapter", "null"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 4: "Issue the resolution steps on contentTimeline."
    \* Note: AdapterReady is the asynchronous continuation of the wgpu adapter selection started in Device timeline step 3; it remains on the Device timeline and is not a Queue timeline step.
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline, message)
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \ {request}
    /\ IF outcome = "adapter"
       THEN /\ adapter \notin backendAdapters
            /\ backendAdapters' = backendAdapters \cup {adapter}
            /\ adapterState' = ReplaceValue(adapterState, adapter, "valid")
       ELSE /\ UNCHANGED <<backendAdapters, adapterState, waitVars>>
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, deviceVars, objectVars, scopeVars,
                   completedRequests, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuadapter-requestdevice>
\* Device timeline steps:
DeviceReady(request, device, queue, outcome) ==
    LET adapter == CallAdapter(request)
        timeline == CallTimeline(request)
        message ==
          IF outcome = "created"
          THEN \* Step 5: "Resolve promise with gpuDevice."
               ContentMsg("createDevice", request, device, device, queue,
                          "device", "resolved")
          ELSE \* Step 2.3: "Reject promise with an OperationError."
               ContentMsg("resolveRequest", request, "none", device, "none",
                          "device", "rejected")
    IN
    /\ request \in Called /\ CallKind(request) = "requestDevice"
    /\ CallDevice(request) = device
    /\ request \in pendingDeviceTimelineEvents
    /\ device # queue
    /\ ScriptKind(queue) = "none"
    /\ outcome \in {"created", "operation-error"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 1: "Issue the subsequent steps on contentTimeline."
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline, message)
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \ {request}
    \* Step 3.4: "Let device be the result of creating a new device from adapter with descriptor."
    \* Note: DeviceReady is the asynchronous continuation of the wgpu device creation started in Device timeline step 3.4; it remains on the Device timeline and is not a Queue timeline step.
    /\ IF outcome = "created"
       THEN /\ adapter \in backendAdapters
            /\ AdapterStateOf(adapter) = "valid"
            /\ device \notin backendDevices
            /\ ~IsBackendQueue(queue)
            /\ backendDevices' = backendDevices \cup {device}
            /\ backendQueues' = backendQueues \cup {<<queue, device>>}
            /\ backendDeviceAdapter' = ReplaceValue(backendDeviceAdapter, device, adapter)
            \* Step 3.5: "Set adapter.[[adapter]].[[state]] to"
            /\ adapterState' = ReplaceValue(adapterState, adapter, "consumed")
       ELSE /\ UNCHANGED <<backendDevices, backendQueues, backendDeviceAdapter,
                          adapterState, waitVars>>
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendAdapters, owners, kinds, invalid,
                   lost, dependencies, unavailable, destroyed, commandBuffers,
                   scopeVars, completedRequests, lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createcomputepipelineasync>
\* Device timeline steps:
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-createrenderpipelineasync>
\* Device timeline steps:
PipelineComplete(request, device, outcome) ==
    LET timeline == CallTimeline(request)
        object == CallObject(request)
        kind == CallKind(request)
        \* Step 1: "If pipeline is valid or this is lost:"
        \* Step 2: "If pipeline is invalid and error is an internal error,"
        \* Step 3: "If pipeline is invalid and error is a validation error,"
        message ==
          IF outcome \in {"created", "lost"}
          THEN \* Step 1.1: "Issue the following steps on contentTimeline:"
               ContentMsg("resolveObject", request, object, device, "none",
                          kind, "resolved")
          ELSE \* Step 2: "If pipeline is invalid and error is an internal error,"
               \* Step 3: "If pipeline is invalid and error is a validation error,"
               ContentMsg("resolveRequest", request, object, device, "none",
                          kind, "rejected")
    IN
    /\ request \in Called
    /\ CallKind(request) \in {"computePipeline", "renderPipeline"}
    /\ CallDevice(request) = device
    /\ request \in pendingDeviceTimelineEvents
    /\ OwnerMatches(device, object)
    /\ KindOf(object) = kind
    /\ outcome \in {"created", "validation-error", "internal-error", "lost"}
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 3: "Listen for timeline event event on this.[[device]], handled by"
    \* Note: PipelineComplete is the asynchronous continuation of pipeline creation, which stays on the Device timeline and is not a Queue timeline step; its subsequent Device timeline steps issue the content timeline steps.
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline, message)
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \ {request}
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars, completedRequests,
                   lifecycleVars, violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline steps:
MapComplete(request, device, buffer, outcome) ==
    LET wait == WaitFor(request)
        timeline == CallTimeline(request)
        hasOutcome == request \notin completedRequests /\ request \notin Settled
        errorEffect == ErrorEffect(device, outcome = "failed")
        rejectMessage == ContentMsg("resolveRequest", request, "none", device, "none",
                                    "none", "rejected")
    IN
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ WaitActive(request)
    /\ wait.kind = "map"
    /\ wait.device = device
    /\ wait.object = buffer
    /\ Owned(buffer)
    /\ device \notin lost
    /\ outcome \in {"mapped", "failed"}
    /\ WaitSatisfied(wait)
    /\ ErrorEffectFits(device, outcome = "failed", IF hasOutcome THEN 1 ELSE 0)
    /\ errorScopes' = errorEffect.errorScopes
    /\ uncapturedPending' = errorEffect.uncapturedPending
    \* Step 1: "Set deviceLost to true if this.[[device]] is lost, and false otherwise."
    \* Note: the guard device \notin lost fixes deviceLost to false.
    \* Step 2: "If deviceLost:"
    \* Note: deviceLost is false, so the Otherwise branch runs.
    \* Step 2.2: "Let internalStateAtCompletion be this.[[internal state]]."
    /\ buffer \in unavailable /\ buffer \notin destroyed
    \* Step 2.3: "Let dataForMappedRegion be the contents of this starting at offset offset, for rangeSize bytes."
    \* Step 2.4: "Issue the map success steps on the contentTimeline."
    /\ waits' = waits \ {wait}
    /\ mapSuccesses' =
          IF outcome = "mapped"
          THEN mapSuccesses \cup {<<request, wait.lastUse>>}
          ELSE mapSuccesses
    /\ unavailable' =
          IF outcome = "failed" THEN unavailable \ {buffer} ELSE unavailable
    /\ IF hasOutcome
       THEN /\ Len(ContentQueue(timeline)) < QueueBound
            /\ contentTimelineQueues' =
                  Enqueue(errorEffect.contentTimelineQueues, timeline,
                    IF outcome = "mapped"
                    THEN ContentMsg("resolveRequest", request, "none", device, "none",
                                    "none", "resolved")
                    ELSE \* Note: a live-device map-callback failure is a code path beyond the standard's live branch; the code rejects through the content timeline map failure steps and restores the buffer to available, recorded by `unavailable'` above.
                         rejectMessage)
       ELSE /\ contentTimelineQueues' = errorEffect.contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, queueLastJob, queueExecuted,
                   lastBufferUse, ran, backendVars, lifecycleVars,
                   violationVars, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline steps:
MapCompleteOnLoss(request, device, buffer) ==
    LET wait == WaitFor(request)
        timeline == CallTimeline(request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "map"
    /\ CallDevice(request) = device
    /\ WaitActive(request)
    /\ wait.kind = "map"
    /\ wait.device = device
    /\ wait.object = buffer
    /\ Owned(buffer)
    /\ device \in lost
    \* Step 1: "Set deviceLost to true if this.[[device]] is lost, and false otherwise."
    \* Note: the guard device \in lost fixes deviceLost to true.
    \* Step 2: "If deviceLost:"
    /\ waits' = waits \ {wait}
    /\ IF request \notin completedRequests /\ request \notin Settled
       THEN /\ Len(ContentQueue(timeline)) < QueueBound
            \* Step 2.1: "Issue the map failure steps on contentTimeline."
            /\ contentTimelineQueues' =
                  Enqueue(contentTimelineQueues, timeline,
                    ContentMsg("resolveRequest", request, "none", device, "none",
                               "none", "rejected"))
       ELSE UNCHANGED contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, queueLastJob, queueExecuted,
                   lastBufferUse, ran, mapSuccesses, backendVars, scopeVars,
                   lifecycleVars, violationVars, requestVars>>


\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Device timeline steps:
WorkDoneComplete(request, device) ==
    LET wait == WaitFor(request)
        timeline == CallTimeline(request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    \* Step 1: "Let event occur upon the completion of"
    /\ WaitActive(request)
    /\ wait.kind = "workDone"
    /\ wait.device = device
    /\ device \notin lost
    /\ WaitSatisfied(wait)
    /\ EarlierWorkDoneEnded(request, device)
    /\ EarlierPendingMapWaits(request, device)
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 2: "Listen for timeline event event"
    /\ waits' = waits \ {wait}
    \* Step 1: "Resolve promise."
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline,
          ContentMsg("resolveRequest", request, "none", device, "none",
                     "none", "resolved"))
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, queueLastJob, queueExecuted,
                   lastBufferUse, ran, mapSuccesses, backendVars, scopeVars,
                   lifecycleVars, violationVars, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-onsubmittedworkdone>
\* Device timeline steps:
WorkDoneCompleteOnLoss(request, device) ==
    LET wait == WaitFor(request)
        timeline == CallTimeline(request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "workDone"
    /\ CallDevice(request) = device
    \* Step 1: "Let event occur upon the completion of"
    /\ WaitActive(request)
    /\ wait.kind = "workDone"
    /\ wait.device = device
    /\ device \in lost
    \* Step 2: "Listen for timeline event event"
    /\ EarlierWorkDoneEnded(request, device)
    /\ EarlierPendingMapWaits(request, device)
    /\ waits' = waits \ {wait}
    /\ IF request \notin completedRequests /\ request \notin Settled
       THEN /\ Len(ContentQueue(timeline)) < QueueBound
            \* Step 1: "Resolve promise."
            /\ contentTimelineQueues' =
                  Enqueue(contentTimelineQueues, timeline,
                    ContentMsg("resolveRequest", request, "none", device, "none",
                               "none", "resolved"))
       ELSE UNCHANGED contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, queueLastJob, queueExecuted,
                   lastBufferUse, ran, mapSuccesses, backendVars, scopeVars,
                   lifecycleVars, violationVars, requestVars>>

\* <https://www.w3.org/TR/webgpu/#dom-gpushadermodule-getcompilationinfo>
\* Device timeline steps:
CompilationInfoComplete(request, device) ==
    LET timeline == CallTimeline(request)
    IN
    /\ request \in Called
    /\ CallKind(request) = "compilationInfo"
    /\ CallDevice(request) = device
    \* Step 1: "Let event occur upon the (successful or unsuccessful) completion of"
    \* Note: CompilationInfoComplete is the asynchronous continuation of shader module creation on the Device timeline; it is not a Queue timeline step.
    /\ request \in pendingDeviceTimelineEvents
    /\ device \notin lost
    /\ request \notin completedRequests
    /\ request \notin Settled
    /\ Len(ContentQueue(timeline)) < QueueBound
    \* Step 2: "Listen for timeline event event"
    \* Step 4: "Resolve promise with info."
    /\ contentTimelineQueues' = Enqueue(contentTimelineQueues, timeline,
          ContentMsg("resolveRequest", request, "none", device, "none",
                     "none", "resolved"))
    /\ pendingDeviceTimelineEvents' = pendingDeviceTimelineEvents \ {request}
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendVars, scopeVars, completedRequests,
                   lifecycleVars, violationVars, waitVars>>

---------------------------------------------------------------------------
\* Errors and error scopes.

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Device timeline steps:
DispatchError(device, kind, captured) ==
    LET effect == DispatchErrorEffect(device, kind)
        current == HasCurrentScope(StackOf(device), kind)
        isLost == device \in lost
        errorQueued == effect.contentTimelineQueues # contentTimelineQueues
    IN
    /\ IsBackendDevice(device)
    /\ ~isLost
    /\ ~errorQueued \/ Len(ContentQueue(ScriptTimelineOf(device))) < QueueBound
    /\ scopeViolations' =
          IF (captured = "captured") # current
          THEN scopeViolations \cup {<<device, "attribution">>}
          ELSE scopeViolations
    /\ lostViolations' = lostViolations
    /\ errorScopes' = effect.errorScopes
    /\ uncapturedPending' = effect.uncapturedPending
    /\ contentTimelineQueues' = effect.contentTimelineQueues
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   queueTimelineQueues, backendVars,
                   acceptedInvalid, acceptedDuplicate, acceptedUnusable,
                   acceptedQueueState, stateViolations, requestVars,
                   lifecycleVars, waitVars>>

---------------------------------------------------------------------------
\* Queue timeline: jobs appended by Device timeline steps.

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Queue timeline steps:
\* Step 1: "For each commandBuffer in commandBuffers:"
QueueSubmitSteps(device) ==
    LET queueId == QueueOfDevice(device)
        queue == QueueTimeline(queueId)
        job == Head(queue)
    IN
    \* Step 1.1: "Execute each command in commandBuffer.[[command_list]]."
    /\ IsBackendDevice(device)
    /\ queueId # "none"
    /\ device \notin lost
    /\ queue # <<>>
    /\ job.type = "submit"
    /\ queueTimelineQueues' = ReplaceValue(queueTimelineQueues, queueId, Tail(queue))
    /\ queueExecuted' = ReplaceValue(queueExecuted, queueId, job.number)
    /\ ran' = ran \cup Range(job.commandBuffers)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   contentTimelineQueues, adapterVars, deviceVars, objectVars,
                   scopeVars, requestVars, lifecycleVars, violationVars,
                   queueLastJob, lastBufferUse, waits, mapSuccesses>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* Queue timeline steps:
\* Step 1: "Write contents into buffer starting at bufferOffset."
QueueWriteBufferSteps(device, buffer) ==
    LET queueId == QueueOfDevice(device)
        queue == QueueTimeline(queueId)
        job == Head(queue)
    IN
    /\ IsBackendDevice(device)
    /\ queueId # "none"
    /\ device \notin lost
    /\ queue # <<>>
    /\ job.type = "writeBuffer"
    /\ job.object = buffer
    /\ queueTimelineQueues' = ReplaceValue(queueTimelineQueues, queueId, Tail(queue))
    /\ queueExecuted' = ReplaceValue(queueExecuted, queueId, job.number)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   contentTimelineQueues, adapterVars, deviceVars, objectVars,
                   scopeVars, requestVars, lifecycleVars, violationVars,
                   queueLastJob, lastBufferUse, waits, ran, mapSuccesses>>

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Queue timeline steps:
\* Step 9: For each z in the range [0, copySize.depthOrArrayLayers − 1]: ... Set texel block ... to be an equivalent texel representation to the texel block described by dataBytes at offset blockOffset.
QueueWriteTextureSteps(device, texture) ==
    LET queueId == QueueOfDevice(device)
        queue == QueueTimeline(queueId)
        job == Head(queue)
    IN
    /\ IsBackendDevice(device)
    /\ queueId # "none"
    /\ device \notin lost
    /\ queue # <<>>
    /\ job.type = "writeTexture"
    /\ job.object = texture
    /\ queueTimelineQueues' = ReplaceValue(queueTimelineQueues, queueId, Tail(queue))
    /\ queueExecuted' = ReplaceValue(queueExecuted, queueId, job.number)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   contentTimelineQueues, adapterVars, deviceVars, objectVars,
                   scopeVars, requestVars, lifecycleVars, violationVars,
                   queueLastJob, lastBufferUse, waits, ran, mapSuccesses>>

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-unmap>
\* Queue timeline steps:
\* Step 3.1.1: "Update the contents of this at offset bufferUpdate.offset with the data bufferUpdate.data."
QueueUnmapWriteSteps(device, buffer) ==
    LET queueId == QueueOfDevice(device)
        queue == QueueTimeline(queueId)
        job == Head(queue)
    IN
    /\ IsBackendDevice(device)
    /\ queueId # "none"
    /\ device \notin lost
    /\ queue # <<>>
    /\ job.type = "unmapWrite"
    /\ job.object = buffer
    /\ queueTimelineQueues' = ReplaceValue(queueTimelineQueues, queueId, Tail(queue))
    /\ queueExecuted' = ReplaceValue(queueExecuted, queueId, job.number)
    /\ UNCHANGED <<calls, settles, scriptVars, deviceTimelineQueues,
                   contentTimelineQueues, adapterVars, deviceVars, objectVars,
                   scopeVars, requestVars, lifecycleVars, violationVars,
                   queueLastJob, lastBufferUse, waits, ran, mapSuccesses>>

---------------------------------------------------------------------------
\* Usage scopes: recorded per validation call from the graphics timeline.

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-usage-scope-add>
UsageScopeEntry(scopeId, subresource, usage) ==
    LET key == <<scopeId, subresource>>
        usages == ValueOf(usageScopes, key, <<>>)
    IN
    /\ usage \in InternalUsages
    /\ ~(\E result \in usageScopeResults : result[1] = scopeId)
    /\ Len(usages) < QueueBound
    \* Step 1: "If usageScope[subresource] does not exist, set it to []."
    \* Step 2: "Append usage to usageScope[subresource]."
    /\ usageScopes' = ReplaceValue(usageScopes, key, Append(usages, usage))
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, backendVars,
                   scopeVars, requestVars, lostResolved, usageScopeResults,
                   violationVars, waitVars>>

\* <https://www.w3.org/TR/webgpu/#usage-scope-validation>
\* Records one usage scope validation result.
UsageScopeResult(scopeId, outcome) ==
    \* "A usage scope scope passes usage scope validation if, for each
    \* [subresource, usageList] in scope, usageList is a compatible usage list."
    /\ outcome \in {"valid", "invalid"}
    /\ ~(\E result \in usageScopeResults : result[1] = scopeId)
    /\ usageScopeResults' = usageScopeResults \cup {<<scopeId, outcome>>}
    /\ UNCHANGED <<calls, settles, scriptVars, timelineVars, backendVars,
                   scopeVars, requestVars, lostResolved, usageScopes, violationVars, waitVars>>

---------------------------------------------------------------------------
\* Stutters once every promise has settled and the bounded model has no queued timeline work.
Done ==
    /\ \A p \in Promises : p \in Called /\ p \in Settled
    /\ \A pair \in deviceTimelineQueues : pair[2] = <<>>
    /\ \A pair \in contentTimelineQueues : pair[2] = <<>>
    /\ \A pair \in queueTimelineQueues :
          \A i \in 1..Len(pair[2]) :
              pair[2][i].type \in {"submit", "writeBuffer", "writeTexture", "unmapWrite"}
    /\ waits = {}
    /\ \A pair \in uncapturedPending : pair[2] = <<>>
    /\ UNCHANGED vars

Next ==
    \* Content timeline calls.
    \/ \E p \in Promises, a \in Objects, t \in ContentTimelines :
          RequestAdapterCall(p, a, t)
    \/ \E p \in Promises, d \in Devices, t \in ContentTimelines :
          OnSubmittedWorkDoneCall(p, d, t)
    \/ \E p \in Promises, d \in Devices, a \in Objects, t \in ContentTimelines :
          RequestDeviceCall(p, d, a, t)
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines,
         mode \in {"read", "write"} :
          MapAsyncCall(p, d, b, mode, t)
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines :
          MapAsyncRejectedCall(p, d, b, t)
    \/ \E b \in Objects, t \in ContentTimelines :
          GetMappedRangeCall(b, t)
    \/ \E p \in Promises, d \in Devices, o \in Objects, t \in ContentTimelines :
          GetCompilationInfoCall(p, d, o, t)
          \/ CreateComputePipelineAsyncCall(p, d, o, t)
          \/ CreateRenderPipelineAsyncCall(p, d, o, t)
          \/ PopErrorScopeCall(p, d, t)
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"buffer", "texture", "querySet", "shaderModule", "sampler",
          "textureView", "bindGroup", "bindGroupLayout", "pipelineLayout",
          "computePipeline", "renderPipeline", "commandBuffer",
          "renderBundle"}, mappedAtCreation \in BOOLEAN :
          CreateObject(o, d, kind, mappedAtCreation, t)
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"computePipeline", "renderPipeline"} :
          ResolveObject(o, d, kind, t)
    \/ \E r \in Promises, o \in Objects, t \in ContentTimelines :
          AdapterCreated(r, o, t)
    \/ \E r \in Promises, d \in Devices, q \in Objects, t \in ContentTimelines :
          DeviceCreated(r, d, q, t)
    \/ \E o \in Objects, t \in ContentTimelines :
          BufferUnmapCall(o, t) \/ BufferDestroyCall(o, t)
          \/ TextureDestroyCall(o, t) \/ QuerySetDestroyCall(o, t)
          \/ DeviceDestroyCall(o, t)
    \/ \E d \in Devices, f \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          PushErrorScopeCall(d, f, t)
    \/ \E q \in Objects, t \in ContentTimelines, n \in 0..2 :
         \E cbs \in [1..n -> Objects] : QueueSubmitCall(q, cbs, t)
    \/ \E q \in Objects, o \in Objects, t \in ContentTimelines :
          QueueWriteBufferCall(q, o, t) \/ QueueWriteTextureCall(q, o, t)
    \/ \E p \in Promises, t \in ContentTimelines,
         outcome \in {"resolved", "rejected"} :
          Settle(p, outcome, t)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"},
         t \in ContentTimelines :
          DeviceLostResolved(d, reason, t)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          UncapturedError(d, kind, t)

    \* Device timeline: messages and state steps.
    \/ \E r \in Promises, a \in Objects : RequestAdapterDevice(r, a)
    \/ \E r \in Promises, a \in Objects, d \in Devices, q \in Objects :
          RequestDeviceDevice(r, a, d, q)
    \/ \E r \in Promises, d \in Devices : OnSubmittedWorkDoneDevice(r, d)
    \/ \E r \in Promises, d \in Devices, m \in Objects :
          GetCompilationInfoDevice(r, d, m)
    \/ \E o \in Objects : UnmapDevice(o) \/ DestroyObject(o)
    \/ \E d \in Devices, n \in 0..2 :
         \E cbs \in [1..n -> Objects], errored \in BOOLEAN :
          /\ errored => d \notin lost
          /\ Submit(d, cbs, errored)
    \/ \E d \in Devices : QueueSubmitSteps(d)
    \/ \E d \in Devices, b \in Objects :
          QueueWriteBufferSteps(d, b) \/ QueueUnmapWriteSteps(d, b)
    \/ \E d \in Devices, t \in Objects : QueueWriteTextureSteps(d, t)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ errored => d \notin lost
          /\ WriteBuffer(d, b, errored)
    \/ \E d \in Devices, t \in Objects, errored \in BOOLEAN :
          /\ errored => d \notin lost
          /\ WriteTexture(d, t, errored)
    \/ \E d \in Devices : MapAsyncEarlyReject(d)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ errored => d \notin lost
          /\ MapAsyncDevice(d, b, errored)
    \/ \E d \in Devices, f \in {"validation", "out-of-memory", "internal"} :
          PushErrorScope(d, f)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects,
         errored \in BOOLEAN :
          /\ o \notin deps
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

    \* Device timeline asynchronous continuations.
    \/ \E r \in Promises, a \in Objects, outcome \in {"adapter", "null"} :
          AdapterReady(r, a, outcome)
    \/ \E r \in Promises, d \in Devices, q \in Objects,
         outcome \in {"created", "operation-error"} :
          DeviceReady(r, d, q, outcome)
    \/ \E r \in Promises, d \in Devices,
         outcome \in {"created", "validation-error", "internal-error", "lost"} :
          PipelineComplete(r, d, outcome)
    \/ \E r \in Promises, d \in Devices : CompilationInfoComplete(r, d)

    \* Device timeline wait completions and device-loss completion.
    \/ \E r \in Promises, d \in Devices, b \in Objects,
         outcome \in {"mapped", "failed"} :
          MapComplete(r, d, b, outcome)
    \/ \E r \in Promises, d \in Devices, b \in Objects :
          MapCompleteOnLoss(r, d, b)
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices : WorkDoneCompleteOnLoss(r, d)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"} :
          /\ d \notin lost
          /\ LET stack == StackOf(d)
                 captured == IF HasCurrentScope(stack, kind)
                             THEN "captured" ELSE "uncaptured"
             IN DispatchError(d, kind, captured)

    \/ Done

Spec ==
    /\ PrecreatedInit /\ [][Next]_vars
    /\ WF_vars(Next)
    /\ \A p \in Promises :
         WF_vars(\E t \in ContentTimelines, outcome \in {"resolved", "rejected"} :
           Settle(p, outcome, t))
    /\ \A d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
         WF_vars(UncapturedError(d, kind, t))
    /\ \A d \in Devices :
         WF_vars(
           \/ QueueSubmitSteps(d)
           \/ \E b \in Objects : QueueWriteBufferSteps(d, b)
           \/ \E b \in Objects : QueueUnmapWriteSteps(d, b)
           \/ \E t \in Objects : QueueWriteTextureSteps(d, t))
    /\ \A p \in Promises, d \in Devices :
         WF_vars(
           \/ \E b \in Objects : MapComplete(p, d, b, "mapped")
           \/ \E b \in Objects : MapComplete(p, d, b, "failed")
           \/ \E b \in Objects : MapCompleteOnLoss(p, d, b)
           \/ WorkDoneComplete(p, d)
           \/ WorkDoneCompleteOnLoss(p, d))

\* Reduced action set for the promise-settlement liveness check.
LivenessNext ==
    \/ \E p \in Promises, a \in Objects, t \in ContentTimelines :
          RequestAdapterCall(p, a, t)
    \/ \E p \in Promises, d \in Devices, t \in ContentTimelines :
          OnSubmittedWorkDoneCall(p, d, t)
    \/ \E p \in Promises, d \in Devices, a \in Objects, t \in ContentTimelines :
          RequestDeviceCall(p, d, a, t)
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines,
         mode \in {"read", "write"} :
          MapAsyncCall(p, d, b, mode, t)
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines :
          MapAsyncRejectedCall(p, d, b, t)
    \/ \E p \in Promises, d \in Devices, o \in Objects, t \in ContentTimelines :
          GetCompilationInfoCall(p, d, o, t)
          \/ CreateComputePipelineAsyncCall(p, d, o, t)
          \/ CreateRenderPipelineAsyncCall(p, d, o, t)
          \/ PopErrorScopeCall(p, d, t)
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"buffer", "shaderModule"} :
          CreateObject(o, d, kind, FALSE, t)
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"computePipeline", "renderPipeline"} :
          ResolveObject(o, d, kind, t)
    \/ \E r \in Promises, o \in Objects, t \in ContentTimelines :
          AdapterCreated(r, o, t)
    \/ \E r \in Promises, d \in Devices, q \in Objects, t \in ContentTimelines :
          DeviceCreated(r, d, q, t)
    \/ \E p \in Promises, t \in ContentTimelines,
         outcome \in {"resolved", "rejected"} :
          Settle(p, outcome, t)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"},
         t \in ContentTimelines :
          DeviceLostResolved(d, reason, t)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          UncapturedError(d, kind, t)
    \/ \E r \in Promises, a \in Objects : RequestAdapterDevice(r, a)
    \/ \E r \in Promises, a \in Objects, d \in Devices, q \in Objects :
          RequestDeviceDevice(r, a, d, q)
    \/ \E r \in Promises, d \in Devices : OnSubmittedWorkDoneDevice(r, d)
    \/ \E r \in Promises, d \in Devices, m \in Objects :
          GetCompilationInfoDevice(r, d, m)
    \/ \E d \in Devices : QueueSubmitSteps(d)
    \/ \E d \in Devices, b \in Objects :
          QueueWriteBufferSteps(d, b) \/ QueueUnmapWriteSteps(d, b)
    \/ \E d \in Devices, t \in Objects : QueueWriteTextureSteps(d, t)
    \/ \E d \in Devices : MapAsyncEarlyReject(d)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ (Tainted(d, {b}) \/ ~BufferStateOk(d, b)) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ MapAsyncDevice(d, b, errored)
    \/ \E o \in Objects, d \in Devices :
          /\ \E kind \in {"buffer", "shaderModule", "computePipeline",
                           "renderPipeline"} :
               Create(o, d, {}, FALSE, kind)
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
    \/ \E r \in Promises, a \in Objects, outcome \in {"adapter", "null"} :
          AdapterReady(r, a, outcome)
    \/ \E r \in Promises, d \in Devices, q \in Objects,
         outcome \in {"created", "operation-error"} :
          DeviceReady(r, d, q, outcome)
    \/ \E r \in Promises, d \in Devices,
         outcome \in {"created", "validation-error", "internal-error", "lost"} :
          PipelineComplete(r, d, outcome)
    \/ \E r \in Promises, d \in Devices, b \in Objects,
         outcome \in {"mapped", "failed"} :
          MapComplete(r, d, b, outcome)
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices : CompilationInfoComplete(r, d)
    \/ \E r \in Promises, d \in Devices, b \in Objects :
          MapCompleteOnLoss(r, d, b)
    \/ \E r \in Promises, d \in Devices : WorkDoneCompleteOnLoss(r, d)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"} : LoseDevice(d, reason)
    \/ Done

LivenessSpec ==
    /\ PrecreatedInit /\ [][LivenessNext]_vars
    /\ WF_vars(LivenessNext)
    /\ \A p \in Promises :
         WF_vars(\E t \in ContentTimelines, outcome \in {"resolved", "rejected"} :
           Settle(p, outcome, t))
    /\ \A d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
         WF_vars(UncapturedError(d, kind, t))
    /\ \A d \in Devices :
         WF_vars(
           \/ QueueSubmitSteps(d)
           \/ \E b \in Objects : QueueWriteBufferSteps(d, b)
           \/ \E b \in Objects : QueueUnmapWriteSteps(d, b)
           \/ \E t \in Objects : QueueWriteTextureSteps(d, t))
    /\ \A p \in Promises, d \in Devices :
         WF_vars(
           \/ \E b \in Objects : MapComplete(p, d, b, "mapped")
           \/ \E b \in Objects : MapComplete(p, d, b, "failed")
           \/ \E b \in Objects : MapCompleteOnLoss(p, d, b)
           \/ WorkDoneComplete(p, d)
           \/ WorkDoneCompleteOnLoss(p, d))

\* Reduced action set for the empty-init adapter/device creation concern.
DeviceInitNext ==
    \/ \E p \in Promises, a \in Objects, t \in ContentTimelines :
          RequestAdapterCall(p, a, t)
    \/ \E p \in Promises, d \in Devices, a \in Objects, t \in ContentTimelines :
          RequestDeviceCall(p, d, a, t)
    \/ \E p \in Promises, t \in ContentTimelines,
         outcome \in {"resolved", "rejected"} : Settle(p, outcome, t)
    \/ \E r \in Promises, o \in Objects, t \in ContentTimelines :
          AdapterCreated(r, o, t)
    \/ \E r \in Promises, d \in Devices, q \in Objects, t \in ContentTimelines :
          DeviceCreated(r, d, q, t)
    \/ \E r \in Promises, a \in Objects :
          RequestAdapterDevice(r, a)
    \/ \E r \in Promises, a \in Objects, d \in Devices, q \in Objects :
          RequestDeviceDevice(r, a, d, q)
    \/ \E r \in Promises, a \in Objects, outcome \in {"adapter", "null"} :
          AdapterReady(r, a, outcome)
    \/ \E r \in Promises, d \in Devices, q \in Objects,
         outcome \in {"created", "operation-error"} :
          DeviceReady(r, d, q, outcome)
    \/ Done

\* Reduced action set for the mapAsync/onSubmittedWorkDone ordering concern.
MapWorkDoneNext ==
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines :
          CreateObject(o, d, "buffer", FALSE, t)
    \/ \E o \in Objects, d \in Devices :
          Create(o, d, {}, FALSE, "buffer")
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines,
         mode \in {"read", "write"} :
          MapAsyncCall(p, d, b, mode, t)
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines :
          MapAsyncRejectedCall(p, d, b, t)
    \/ \E p \in Promises, d \in Devices, t \in ContentTimelines :
          OnSubmittedWorkDoneCall(p, d, t)
    \/ \E b \in Objects, t \in ContentTimelines :
          BufferUnmapCall(b, t)
    \/ \E p \in Promises, t \in ContentTimelines,
         outcome \in {"resolved", "rejected"} : Settle(p, outcome, t)
    \/ \E d \in Devices : MapAsyncEarlyReject(d)
    \/ \E d \in Devices, b \in Objects :
          /\ ~Tainted(d, {b}) /\ BufferStateOk(d, b)
          /\ MapAsyncDevice(d, b, FALSE)
    \/ \E r \in Promises, d \in Devices : OnSubmittedWorkDoneDevice(r, d)
    \/ \E o \in Objects : UnmapDevice(o)
    \/ \E d \in Devices : QueueSubmitSteps(d)
    \/ \E d \in Devices, b \in Objects :
          QueueWriteBufferSteps(d, b) \/ QueueUnmapWriteSteps(d, b)
    \/ \E d \in Devices, t \in Objects : QueueWriteTextureSteps(d, t)
    \/ \E r \in Promises, d \in Devices, b \in Objects,
         outcome \in {"mapped", "failed"} :
          MapComplete(r, d, b, outcome)
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices, b \in Objects :
          MapCompleteOnLoss(r, d, b)
    \/ \E r \in Promises, d \in Devices : WorkDoneCompleteOnLoss(r, d)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          UncapturedError(d, kind, t)
    \/ Done

\* Reduced liveness action set for mapAsync/onSubmittedWorkDone settlement.
MapWorkDoneLivenessNext ==
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines :
          CreateObject(o, d, "buffer", FALSE, t)
    \/ \E o \in Objects, d \in Devices :
          Create(o, d, {}, FALSE, "buffer")
    \/ \E p \in Promises, d \in Devices, b \in Objects, t \in ContentTimelines,
         mode \in {"read", "write"} :
          MapAsyncCall(p, d, b, mode, t)
    \/ \E p \in Promises, d \in Devices, t \in ContentTimelines :
          OnSubmittedWorkDoneCall(p, d, t)
    \/ \E p \in Promises, t \in ContentTimelines,
         outcome \in {"resolved", "rejected"} : Settle(p, outcome, t)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"},
         t \in ContentTimelines :
          DeviceLostResolved(d, reason, t)
    \/ \E d \in Devices, b \in Objects, errored \in BOOLEAN :
          /\ (Tainted(d, {b}) \/ ~BufferStateOk(d, b)) /\ d \notin lost => errored
          /\ errored => d \notin lost
          /\ MapAsyncDevice(d, b, errored)
    \/ \E r \in Promises, d \in Devices : OnSubmittedWorkDoneDevice(r, d)
    \/ \E d \in Devices : QueueSubmitSteps(d)
    \/ \E d \in Devices, b \in Objects :
          QueueWriteBufferSteps(d, b) \/ QueueUnmapWriteSteps(d, b)
    \/ \E d \in Devices, t \in Objects : QueueWriteTextureSteps(d, t)
    \/ \E r \in Promises, d \in Devices, b \in Objects :
          MapComplete(r, d, b, "failed")
    \/ \E r \in Promises, d \in Devices : WorkDoneComplete(r, d)
    \/ \E r \in Promises, d \in Devices, b \in Objects :
          MapCompleteOnLoss(r, d, b)
    \/ \E r \in Promises, d \in Devices : WorkDoneCompleteOnLoss(r, d)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"} : LoseDevice(d, reason)
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          UncapturedError(d, kind, t)
    \/ Done

MapWorkDoneLivenessSpec ==
    /\ PrecreatedInit /\ [][MapWorkDoneLivenessNext]_vars
    /\ WF_vars(MapWorkDoneLivenessNext)
    /\ \A p \in Promises :
         WF_vars(\E t \in ContentTimelines, outcome \in {"resolved", "rejected"} :
           Settle(p, outcome, t))
    /\ \A d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
         WF_vars(UncapturedError(d, kind, t))
    /\ \A d \in Devices :
         WF_vars(
           \/ QueueSubmitSteps(d)
           \/ \E b \in Objects : QueueWriteBufferSteps(d, b)
           \/ \E b \in Objects : QueueUnmapWriteSteps(d, b)
           \/ \E t \in Objects : QueueWriteTextureSteps(d, t))
    /\ \A p \in Promises, d \in Devices :
         WF_vars(
           \/ \E b \in Objects : MapComplete(p, d, b, "mapped")
           \/ \E b \in Objects : MapComplete(p, d, b, "failed")
           \/ \E b \in Objects : MapCompleteOnLoss(p, d, b)
           \/ WorkDoneComplete(p, d)
           \/ WorkDoneCompleteOnLoss(p, d))

\* Queue-jobs config terminal state: all queues drained.
QueueJobsDone ==
    /\ \A pair \in deviceTimelineQueues : pair[2] = <<>>
    /\ \A pair \in contentTimelineQueues : pair[2] = <<>>
    /\ \A pair \in queueTimelineQueues : pair[2] = <<>>
    /\ waits = {}
    /\ UNCHANGED vars

\* Reduced action set for queue submit/write job progress and empty submit.
QueueJobsNext ==
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"buffer", "texture", "commandBuffer"} :
          CreateObject(o, d, kind, FALSE, t)
    \/ \E o \in Objects, d \in Devices, kind \in {"buffer", "texture"} :
          Create(o, d, {}, FALSE, kind)
    \/ \E o \in Objects, d \in Devices :
          Finish(o, d, {}, FALSE, "commandBuffer")
    \/ \E q \in Objects, t \in ContentTimelines, n \in 0..1 :
         \E cbs \in [1..n -> Objects] : QueueSubmitCall(q, cbs, t)
    \/ \E q \in Objects, o \in Objects, t \in ContentTimelines :
          QueueWriteBufferCall(q, o, t) \/ QueueWriteTextureCall(q, o, t)
    \/ \E d \in Devices, n \in 0..1 :
         \E cbs \in [1..n -> Objects], errored \in BOOLEAN :
          /\ ((Tainted(d, Range(cbs)) \/ ~IsUnique(cbs)
               \/ SubmitUnavailable(d, cbs)) /\ d \notin lost) => errored
          /\ errored => d \notin lost
          /\ Submit(d, cbs, errored)
    \/ \E d \in Devices : QueueSubmitSteps(d)
    \/ \E d \in Devices, b \in Objects :
          /\ ~Tainted(d, {b}) /\ BufferStateOk(d, b)
          /\ WriteBuffer(d, b, FALSE)
    \/ \E d \in Devices, b \in Objects : QueueWriteBufferSteps(d, b)
    \/ \E d \in Devices, o \in Objects :
          /\ ~Tainted(d, {o}) /\ TextureStateOk(d, o)
          /\ WriteTexture(d, o, FALSE)
    \/ \E d \in Devices, o \in Objects : QueueWriteTextureSteps(d, o)
    \/ QueueJobsDone

\* Reduced action set for the safety model.
SafetyDone ==
    /\ \A pair \in deviceTimelineQueues : pair[2] = <<>>
    /\ \A pair \in contentTimelineQueues : pair[2] = <<>>
    /\ \A pair \in queueTimelineQueues : pair[2] = <<>>
    /\ waits = {}
    /\ UNCHANGED vars

SafetyNext ==
    \/ \E o \in Objects, d \in Devices, t \in ContentTimelines,
         kind \in {"buffer", "commandBuffer"},
         mappedAtCreation \in BOOLEAN :
          CreateObject(o, d, kind, mappedAtCreation, t)
    \/ \E o \in Objects, t \in ContentTimelines :
          BufferDestroyCall(o, t) \/ DeviceDestroyCall(o, t)
    \/ \E o \in Objects : DestroyObject(o)
    \/ \E o \in Objects, d \in Devices, r \in Objects, errored \in BOOLEAN :
          /\ o \notin {r}
          /\ errored => d \notin lost
          /\ Create(o, d, {r}, errored, "buffer")
    \/ \E o \in Objects, d \in Devices, r \in Objects, errored \in BOOLEAN :
          /\ o \notin {r}
          /\ errored => d \notin lost
          /\ Finish(o, d, {r}, errored, "commandBuffer")
    \/ \E d \in Devices, kind \in {"validation", "out-of-memory", "internal"},
         t \in ContentTimelines :
          UncapturedError(d, kind, t)
    \/ \E d \in Devices, reason \in {"destroyed", "unknown"} : LoseDevice(d, reason)
    \/ SafetyDone

SafetySpec == PrecreatedInit /\ [][SafetyNext]_vars

---------------------------------------------------------------------------
\* Properties

\* <https://www.w3.org/TR/webgpu/#compatible-usage-list>
\* "Each usage in U is input, constant, storage-read, or attachment-read."
\* "Each usage in U is storage."
\* "Each usage in U is attachment."
\* <https://www.w3.org/TR/webgpu/#usage-scope-validation>
\* "A usage scope scope passes usage scope validation if, for each
\* [subresource, usageList] in scope, usageList is a compatible usage list."
UsageScopesCompatible ==
    \A result \in usageScopeResults :
        (result[2] = "valid") = UsageScopePasses(result[1])

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "Several operations in WebGPU return promises." Each promise is created
\* once per call and Settle records a settlement only once.
SettledOnce ==
    /\ Settled \subseteq Called
    /\ \A i, j \in 1..Len(settles) : settles[i] = settles[j] => i = j

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "For some GPUQueue q, if p1 = q.onSubmittedWorkDone() is called before
\* p2 = q.onSubmittedWorkDone(), then p1 must settle before p2."
Ordered(kind) ==
    \A i, j \in 1..Len(calls) :
        /\ MustPrecede(i, j)
        /\ calls[i].kind = kind
        /\ calls[j].promise \in Settled
        => /\ calls[i].promise \in Settled
           /\ Position(calls[i].promise) < Position(calls[j].promise)

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "For some GPUQueue q, if p1 = q.onSubmittedWorkDone() is called before
\* p2 = q.onSubmittedWorkDone(), then p1 must settle before p2."
WorkDoneInCallOrder == Ordered("workDone")

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "For some GPUQueue q and GPUBuffer b on the same GPUDevice, if
\* p1 = b.mapAsync() is called before p2 = q.onSubmittedWorkDone(), then
\* p1 must settle before p2."
EarlierMapsSettleBeforeWorkDone == Ordered("map")

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "It can also happen if an object is created with or from another invalid
\* object ... this case is referred to as contagious invalidity."
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline steps:
InvalidityContagious ==
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>: "If any of the following requirements are unmet"
    \* Step 1 of <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>: "If any of the following conditions are unsatisfied"
    \* Step 3 of <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>: "If any of the following conditions are unsatisfied:"
    acceptedInvalid = {}

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Device timeline steps:
ResourceStateCheckedAtSubmit ==
    \* Step 1: "For each GPUBindingResource in bindGroup"
    \* Step 1: "If any of the following requirements are unmet" — b.[[internal state]] must be "available".
    \* Step 1: "If any of the following requirements are unmet" — t.[[destroyed]] must be false.
    \* Step 1: "If any of the following requirements are unmet" — qs.[[destroyed]] must be false.
    acceptedUnusable = {}

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Device timeline steps:
ResourceStateCheckedAtUse ==
    \* Step 1: "buffer.[[internal state]] is "available"."
    \* Step 3: "destination.texture.[[destroyed]] is false."
    \* Step 3: "this.[[internal state]] is "available"."
    acceptedQueueState = {}

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Device timeline steps:
SubmitCommandBuffersUnique ==
    \* Step 1: "Every GPUCommandBuffer in commandBuffers must be unique."
    acceptedDuplicate = {}

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Device timeline steps:
ErrorScopesFollowSpec ==
    \* Step 1: "Let scope be the current error scope for error and device."
    \* Step 2: "If scope is not undefined:"
    \* Step 2.1: "Append error to scope.[[errors]]."
    \* Step 1: "If this is lost:"
    \* Step 2: "If any of the following requirements are unmet:"
    \* Step 2.1: "Reject promise with an OperationError."
    \* Step 3: "Let scope be the result of popping an item off of this.[[errorScopeStack]]."
    \* Step 4: "Let error be any one of the items in scope.[[errors]], or null if there are none."
    scopeViolations = {}

\* <https://www.w3.org/TR/webgpu/#errors-and-debugging>
\* "After a device is lost, errors are no longer surfaced, where possible."
\* "No errors are generated from a device which is lost."
LostDeviceGeneratesNoError == lostViolations = {}

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 5: "When either of the following events occur"
MapDependencies ==
    \A pair \in mapSuccesses :
        pair[2] <= QueueExecuted(QueueOfDevice(CallDevice(pair[1])))

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "Returned objects refer to internal objects which are manipulated on a
\* device timeline."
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
    /\ \A pair \in scriptTimelines : ScriptKind(pair[1]) # "none"

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "An invalid object will never become valid at a later time, but some valid
\* objects may be invalidated."
InvalidStaysInvalid == [][invalid \subseteq invalid']_vars

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueryset-destroy>
\* Device timeline steps:
DestroyedStaysDestroyed ==
    \* Step 1: "Set this.[[internal state]] to "destroyed"."
    \* Step 1: "Set this.[[destroyed]] to true."
    \* Step 1: "Set this.[[destroyed]] to true."
    [][destroyed \subseteq destroyed']_vars

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "WebGPU does not make any guarantees about the order in which these
\* promises settle (resolve or reject), except for the following:"
PromisesSettle == \A p \in Promises : (p \in Called) ~> (p \in Settled)
=============================================================================
