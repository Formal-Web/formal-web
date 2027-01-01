---------------------------- MODULE WebGPUTrace ----------------------------
EXTENDS Naturals, Sequences, WebGPUTraceData

VARIABLES calls, settles, scriptObjects, scriptKinds, scriptDevices,
          scriptDeviceAdapter, scriptTimelines, scriptPendingMaps,
          scriptMappings, scriptMappedViews,
          deviceTimelineQueues, queueTimelineQueues, contentTimelineQueues,
          queueLastJob, queueExecuted, lastBufferUse, waits, ran, mapSuccesses,
          backendAdapters, adapterState, backendDevices, backendQueues,
          backendDeviceAdapter, owners, kinds, invalid, lost, dependencies,
          unavailable, destroyed, commandBuffers, errorScopes,
          uncapturedPending, completedRequests, pendingDeviceTimelineEvents,
          lostResolved, usageScopes, usageScopeResults, acceptedInvalid,
          acceptedDuplicate, acceptedUnusable, acceptedQueueState,
          stateViolations, scopeViolations, lostViolations, trace_index

modelVars == <<calls, settles, scriptObjects, scriptKinds, scriptDevices,
               scriptDeviceAdapter, scriptTimelines, scriptPendingMaps,
               scriptMappings, scriptMappedViews,
               deviceTimelineQueues, queueTimelineQueues, contentTimelineQueues,
               queueLastJob, queueExecuted, lastBufferUse, waits, ran, mapSuccesses,
               backendAdapters, adapterState, backendDevices, backendQueues,
               backendDeviceAdapter, owners, kinds, invalid, lost,
               dependencies, unavailable, destroyed, commandBuffers,
               errorScopes, uncapturedPending, completedRequests,
               pendingDeviceTimelineEvents, lostResolved, usageScopes,
               usageScopeResults, acceptedInvalid, acceptedDuplicate,
               acceptedUnusable, acceptedQueueState, stateViolations,
               scopeViolations, lostViolations>>

vars == <<calls, settles, scriptObjects, scriptKinds, scriptDevices,
          scriptDeviceAdapter, scriptTimelines, scriptPendingMaps,
          scriptMappings, scriptMappedViews,
          deviceTimelineQueues, queueTimelineQueues, contentTimelineQueues,
          queueLastJob, queueExecuted, lastBufferUse, waits, ran, mapSuccesses,
          backendAdapters, adapterState, backendDevices, backendQueues,
          backendDeviceAdapter, owners, kinds, invalid, lost, dependencies,
          unavailable, destroyed, commandBuffers, errorScopes,
          uncapturedPending, completedRequests, pendingDeviceTimelineEvents,
          lostResolved, usageScopes, usageScopeResults, acceptedInvalid,
          acceptedDuplicate, acceptedUnusable, acceptedQueueState,
          stateViolations, scopeViolations, lostViolations, trace_index>>

Base == INSTANCE WebGPU WITH
    Promises <- {}, Devices <- {}, Objects <- {},
    QueueBound <- 4096, ContentTimelines <- {}

Arg(n) == Trace[trace_index].event_args[n]
TimelineArg == Trace[trace_index].event_args[Len(Trace[trace_index].event_args)]
Deps(first) ==
    {Trace[trace_index].event_args[n] :
        n \in first..(Len(Trace[trace_index].event_args) - 1)}
SeqDeps(first) ==
    SubSeq(Trace[trace_index].event_args, first,
           Len(Trace[trace_index].event_args) - 1)

Step(name) ==
    /\ trace_index <= Len(Trace)
    /\ Trace[trace_index].event = name
    /\ trace_index' = trace_index + 1

Init == Base!Init /\ trace_index = 1

Done ==
    /\ trace_index > Len(Trace)
    /\ UNCHANGED vars

Next ==
    \* Content timeline calls and object creation.
    \/ Step("MapAsyncCall") /\
          Base!MapAsyncCall(Arg(1), Arg(2), Arg(3), Arg(4), TimelineArg)
    \/ Step("MapAsyncRejectedCall") /\
          Base!MapAsyncRejectedCall(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("GetMappedRangeCall") /\
          Base!GetMappedRangeCall(Arg(1), TimelineArg)
    \/ Step("OnSubmittedWorkDoneCall") /\
          Base!OnSubmittedWorkDoneCall(Arg(1), Arg(2), TimelineArg)
    \/ Step("RequestAdapterCall") /\
          Base!RequestAdapterCall(Arg(1), Arg(3), TimelineArg)
    \/ Step("RequestDeviceCall") /\
          Base!RequestDeviceCall(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("CreateComputePipelineAsyncCall") /\
          Base!CreateComputePipelineAsyncCall(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("CreateRenderPipelineAsyncCall") /\
          Base!CreateRenderPipelineAsyncCall(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("GetCompilationInfoCall") /\
          Base!GetCompilationInfoCall(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("PopErrorScopeCall") /\
          Base!PopErrorScopeCall(Arg(1), Arg(2), TimelineArg)
    \/ Step("Settle") /\
          Base!Settle(Arg(1), Arg(2), TimelineArg)
    \/ Step("CreateObject") /\
          Base!CreateObject(Arg(1), Arg(2), Arg(3), Arg(4) = "true", TimelineArg)
    \/ Step("ResolveObject") /\
          Base!ResolveObject(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("AdapterCreated") /\
          Base!AdapterCreated(Arg(1), Arg(2), TimelineArg)
    \/ Step("DeviceCreated") /\
          Base!DeviceCreated(Arg(1), Arg(2), Arg(3), TimelineArg)
    \/ Step("BufferUnmapCall") /\
          Base!BufferUnmapCall(Arg(1), TimelineArg)
    \/ Step("BufferDestroyCall") /\
          Base!BufferDestroyCall(Arg(1), TimelineArg)
    \/ Step("TextureDestroyCall") /\
          Base!TextureDestroyCall(Arg(1), TimelineArg)
    \/ Step("QuerySetDestroyCall") /\
          Base!QuerySetDestroyCall(Arg(1), TimelineArg)
    \/ Step("DeviceDestroyCall") /\
          Base!DeviceDestroyCall(Arg(1), TimelineArg)
    \/ Step("PushErrorScopeCall") /\
          Base!PushErrorScopeCall(Arg(1), Arg(2), TimelineArg)
    \/ Step("QueueSubmitCall") /\
          Base!QueueSubmitCall(Arg(1), SeqDeps(2), TimelineArg)
    \/ Step("QueueWriteBufferCall") /\
          Base!QueueWriteBufferCall(Arg(1), Arg(2), TimelineArg)
    \/ Step("QueueWriteTextureCall") /\
          Base!QueueWriteTextureCall(Arg(1), Arg(2), TimelineArg)

    \* Device timeline calls and state.
    \/ Step("RequestAdapterDevice") /\
          Base!RequestAdapterDevice(Arg(1), Arg(2))
    \/ Step("RequestDeviceDevice") /\
          Base!RequestDeviceDevice(Arg(1), Arg(2), Arg(3), Arg(4))
    \/ Step("OnSubmittedWorkDoneDevice") /\
          Base!OnSubmittedWorkDoneDevice(Arg(1), Arg(2))
    \/ Step("GetCompilationInfoDevice") /\
          Base!GetCompilationInfoDevice(Arg(1), Arg(2), Arg(3))
    \/ Step("UnmapDevice") /\ Base!UnmapDevice(Arg(1))
    \/ Step("QueueSubmitSteps") /\ Base!QueueSubmitSteps(Arg(1))
    \/ Step("QueueWriteBufferSteps") /\
          Base!QueueWriteBufferSteps(Arg(1), Arg(2))
    \/ Step("QueueWriteTextureSteps") /\
          Base!QueueWriteTextureSteps(Arg(1), Arg(2))
    \/ Step("QueueUnmapWriteSteps") /\
          Base!QueueUnmapWriteSteps(Arg(1), Arg(2))
    \/ Step("Create") /\
          Base!Create(Arg(1), Arg(2), Deps(5), Arg(3) = "errored", Arg(4))
    \/ Step("Finish") /\
          Base!Finish(Arg(1), Arg(2), Deps(5), Arg(3) = "errored", Arg(4))
    \/ Step("Submit") /\
          Base!Submit(Arg(1), SeqDeps(3), Arg(2) = "errored")
    \/ Step("WriteBuffer") /\
          Base!WriteBuffer(Arg(1), Arg(3), Arg(2) = "errored")
    \/ Step("WriteTexture") /\
          Base!WriteTexture(Arg(1), Arg(3), Arg(2) = "errored")
    \/ Step("MapAsyncDevice") /\
          Base!MapAsyncDevice(Arg(1), Arg(3), Arg(2) = "errored")
    \/ Step("SetUnavailable") /\ Base!SetUnavailable(Arg(1))
    \/ Step("SetAvailable") /\ Base!SetAvailable(Arg(1))
    \/ Step("DestroyObject") /\ Base!DestroyObject(Arg(1))
    \/ Step("PushErrorScope") /\ Base!PushErrorScope(Arg(1), Arg(2))
    \/ Step("PopErrorScope") /\ Base!PopErrorScope(Arg(1), Arg(2), Arg(3))
    \/ Step("DispatchError") /\ Base!DispatchError(Arg(1), Arg(2), Arg(3))
    \/ Step("UncapturedError") /\
          Base!UncapturedError(Arg(1), Arg(2), TimelineArg)
    \/ Step("LoseDevice") /\ Base!LoseDevice(Arg(1), Arg(2))
    \/ Step("DeviceLostResolved") /\
          Base!DeviceLostResolved(Arg(1), Arg(2), TimelineArg)

    \* Device timeline asynchronous continuations.
    \/ Step("AdapterReady") /\
          Base!AdapterReady(Arg(1), Arg(2), Arg(3))
    \/ Step("DeviceReady") /\
          Base!DeviceReady(Arg(1), Arg(2), Arg(3), Arg(4))
    \/ Step("PipelineComplete") /\
          Base!PipelineComplete(Arg(1), Arg(2), Arg(3))
    \/ Step("CompilationInfoComplete") /\
          Base!CompilationInfoComplete(Arg(1), Arg(2))

    \* Queue timeline (wgpu) completions and device-loss wait completion.
    \/ Step("MapComplete") /\
          Base!MapComplete(Arg(1), Arg(2), Arg(3), Arg(4))
    \/ Step("MapCompleteOnLoss") /\
          Base!MapCompleteOnLoss(Arg(1), Arg(2), Arg(3))
    \/ Step("WorkDoneComplete") /\
          Base!WorkDoneComplete(Arg(1), Arg(2))
    \/ Step("WorkDoneCompleteOnLoss") /\
          Base!WorkDoneCompleteOnLoss(Arg(1), Arg(2))

    \* Resource usage scopes.
    \/ Step("UsageScopeEntry") /\
          Base!UsageScopeEntry(Arg(1), Arg(2), Arg(3))
    \/ Step("UsageScopeResult") /\
          Base!UsageScopeResult(Arg(1), Arg(2))

    \/ Done

\* <https://www.w3.org/TR/webgpu/#compatible-usage-list>
\* "We consider a list U to be a compatible usage list if (and only if) it
\* satisfies any of the following rules:"
UsageScopesCompatible == Base!UsageScopesCompatible

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "Several operations in WebGPU return promises."
SettledOnce == Base!SettledOnce

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "For some GPUQueue q, if p1 = q.onSubmittedWorkDone() is called before
\* p2 = q.onSubmittedWorkDone(), then p1 must settle before p2."
WorkDoneInCallOrder == Base!WorkDoneInCallOrder

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "For some GPUQueue q and GPUBuffer b on the same GPUDevice, if
\* p1 = b.mapAsync() is called before p2 = q.onSubmittedWorkDone(), then
\* p1 must settle before p2."
EarlierMapsSettleBeforeWorkDone == Base!EarlierMapsSettleBeforeWorkDone

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "this case is referred to as contagious invalidity."
InvalidityContagious == Base!InvalidityContagious

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Device timeline steps:
ResourceStateCheckedAtSubmit ==
    \* Step 1: "If any of the following requirements are unmet" — b.[[internal state]] must be "available".
    Base!ResourceStateCheckedAtSubmit

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writebuffer>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-writetexture>
\* Device timeline steps:
ResourceStateCheckedAtUse ==
    \* Step 1: "buffer.[[internal state]] is "available"."
    \* Step 3: "destination.texture.[[destroyed]] is false."
    Base!ResourceStateCheckedAtUse

\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>
\* Device timeline steps:
SubmitCommandBuffersUnique ==
    \* Step 1: "Every GPUCommandBuffer in commandBuffers must be unique."
    Base!SubmitCommandBuffersUnique

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* <https://www.w3.org/TR/webgpu/#dom-gpudevice-poperrorscope>
\* Device timeline steps:
ErrorScopesFollowSpec ==
    \* Step 1: "Let scope be the current error scope for error and device."
    \* Step 3: "Let scope be the result of popping an item off of this.[[errorScopeStack]]."
    Base!ErrorScopesFollowSpec

\* <https://www.w3.org/TR/webgpu/#errors-and-debugging>
\* "No errors are generated from a device which is lost."
LostDeviceGeneratesNoError == Base!LostDeviceGeneratesNoError

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "An invalid object will never become valid at a later time, but some valid
\* objects may be invalidated."
InvalidStaysInvalid == Base!InvalidStaysInvalid

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "Returned objects refer to internal objects which are manipulated on a
\* device timeline."
TypeOK == Base!TypeOK

\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-mapasync>
\* Step 5: "When either of the following events occur"
MapDependencies == Base!MapDependencies

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "WebGPU does not make any guarantees about the order in which these
\* promises settle (resolve or reject), except for the following:"
AllPromisesSettled == trace_index > Len(Trace) => Base!Called \subseteq Base!Settled

\* <https://www.w3.org/TR/webgpu/#abstract-opdef-dispatch-error>
\* Content timeline steps:
AllUncapturedErrorsDelivered ==
    \* Step 1.1: "Fire a GPUUncapturedErrorEvent named"
    trace_index > Len(Trace) =>
        \A pair \in uncapturedPending : pair[2] = <<>>

\* <https://www.w3.org/TR/webgpu/#asynchrony>
\* "WebGPU does not make any guarantees about the order in which these
\* promises settle (resolve or reject), except for the following:"
\* The traced run must include a mapAsync call followed by an
\* onSubmittedWorkDone call on the same device, or WorkDoneInCallOrder and
\* EarlierMapsSettleBeforeWorkDone are vacuous.
MapAndWorkDoneCallsTraced ==
    trace_index > Len(Trace) =>
        \E i, j \in 1..Len(calls) :
            /\ i < j
            /\ calls[i].kind = "map"
            /\ calls[j].kind = "workDone"
            /\ calls[i].device = calls[j].device
=============================================================================
