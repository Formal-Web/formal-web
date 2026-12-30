---------------------------- MODULE WebGPUTrace ----------------------------
EXTENDS Naturals, Sequences, WebGPUTraceData

VARIABLES calls, settles, scriptObjects, scriptKinds, scriptDevices,
          scriptDeviceAdapter, deviceTimelineQueue, queueTimelineQueue,
          contentTimelineQueue, backendAdapters, adapterState, backendDevices,
          backendQueues, backendDeviceAdapter, owners, kinds, invalid, lost,
          dependencies, unavailable, destroyed, commandBuffers, errorScopes,
          uncapturedPending, completedRequests, lostResolved, acceptedInvalid,
          acceptedDuplicate, acceptedUnusable, acceptedQueueState,
          stateViolations, scopeViolations, lostViolations, trace_index

modelVars == <<calls, settles, scriptObjects, scriptKinds, scriptDevices,
               scriptDeviceAdapter, deviceTimelineQueue, queueTimelineQueue,
               contentTimelineQueue, backendAdapters, adapterState,
               backendDevices, backendQueues, backendDeviceAdapter, owners,
               kinds, invalid, lost, dependencies, unavailable, destroyed,
               commandBuffers, errorScopes, uncapturedPending,
               completedRequests, lostResolved, acceptedInvalid,
               acceptedDuplicate, acceptedUnusable, acceptedQueueState,
               stateViolations, scopeViolations, lostViolations>>

Base == INSTANCE WebGPU WITH
    Promises <- {}, Devices <- {}, Objects <- {}, QueueBound <- 4096

Arg(n) == Trace[trace_index].event_args[n]
Deps(first) ==
    {Trace[trace_index].event_args[n] :
        n \in first..Len(Trace[trace_index].event_args)}
SeqDeps(first) ==
    SubSeq(Trace[trace_index].event_args, first,
           Len(Trace[trace_index].event_args))

Step(name) ==
    /\ trace_index <= Len(Trace)
    /\ Trace[trace_index].event = name
    /\ trace_index' = trace_index + 1

Init == Base!Init /\ trace_index = 1

Next ==
    \* Content timeline calls and object creation.
    \/ Step("MapAsync") /\ Base!MapAsyncCall(Arg(1), Arg(2), Arg(3))
    \/ Step("MapAsyncRejected") /\
          Base!MapAsyncRejectedCall(Arg(1), Arg(2), Arg(3))
    \/ Step("OnSubmittedWorkDone") /\
          Base!OnSubmittedWorkDoneCall(Arg(1), Arg(2))
    \/ Step("RequestAdapter") /\
          Base!RequestAdapterCall(Arg(1), Arg(3))
    \/ Step("RequestDevice") /\
          Base!RequestDeviceCall(Arg(1), Arg(2), Arg(3))
    \/ Step("CreateComputePipelineAsync") /\
          Base!CreateComputePipelineAsyncCall(Arg(1), Arg(2), Arg(3))
    \/ Step("CreateRenderPipelineAsync") /\
          Base!CreateRenderPipelineAsyncCall(Arg(1), Arg(2), Arg(3))
    \/ Step("GetCompilationInfo") /\
          Base!GetCompilationInfoCall(Arg(1), Arg(2), Arg(3))
    \/ Step("PopErrorScopeCall") /\
          Base!PopErrorScopeCall(Arg(1), Arg(2))
    \/ Step("Settle") /\ Base!Settle(Arg(1))
    \/ Step("CreateObject") /\
          Base!CreateObject(Arg(1), Arg(2), Arg(3))
    \/ Step("ResolveObject") /\
          Base!ResolveObject(Arg(1), Arg(2), Arg(3))
    \/ Step("AdapterCreated") /\ Base!AdapterCreated(Arg(1), Arg(2))
    \/ Step("DeviceCreated") /\
          Base!DeviceCreated(Arg(1), Arg(2), Arg(3))
    \/ Step("BufferUnmapCall") /\ Base!BufferUnmapCall(Arg(1))
    \/ Step("BufferDestroyCall") /\ Base!BufferDestroyCall(Arg(1))
    \/ Step("TextureDestroyCall") /\ Base!TextureDestroyCall(Arg(1))
    \/ Step("QuerySetDestroyCall") /\ Base!QuerySetDestroyCall(Arg(1))
    \/ Step("DeviceDestroyCall") /\ Base!DeviceDestroyCall(Arg(1))
    \/ Step("PushErrorScopeCall") /\
          Base!PushErrorScopeCall(Arg(1), Arg(2))
    \/ Step("QueueSubmitCall") /\
          Base!QueueSubmitCall(Arg(1), SeqDeps(2))
    \/ Step("QueueWriteBufferCall") /\
          Base!QueueWriteBufferCall(Arg(1), Arg(2))
    \/ Step("QueueWriteTextureCall") /\
          Base!QueueWriteTextureCall(Arg(1), Arg(2))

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
    \/ Step("State") /\ Arg(2) = "unavailable" /\ Base!SetUnavailable(Arg(1))
    \/ Step("State") /\ Arg(2) = "available" /\ Base!SetAvailable(Arg(1))
    \/ Step("State") /\ Arg(2) = "destroyed" /\ Base!DestroyObject(Arg(1))
    \/ Step("PushErrorScope") /\ Base!PushErrorScope(Arg(1), Arg(2))
    \/ Step("PopErrorScope") /\ Base!PopErrorScope(Arg(1), Arg(2), Arg(3))
    \/ Step("Error") /\ Base!DispatchError(Arg(1), Arg(2), Arg(3))
    \/ Step("UncapturedError") /\
          Base!UncapturedError(Arg(1), Arg(2))
    \/ Step("LoseDevice") /\ Base!LoseDevice(Arg(1), Arg(2))
    \/ Step("DeviceLostResolved") /\
          Base!DeviceLostResolved(Arg(1), Arg(2))

    \* Queue timeline (wgpu) completions.
    \/ Step("AdapterReady") /\
          Base!AdapterReady(Arg(1), Arg(2), Arg(3))
    \/ Step("DeviceReady") /\
          Base!DeviceReady(Arg(1), Arg(2), Arg(3), Arg(4))
    \/ Step("PipelineComplete") /\
          Base!PipelineComplete(Arg(1), Arg(2), Arg(3))
    \/ Step("MapComplete") /\
          Base!MapComplete(Arg(1), Arg(2), Arg(3), Arg(4))
    \/ Step("WorkDoneComplete") /\
          Base!WorkDoneComplete(Arg(1), Arg(2))
    \/ Step("CompilationInfoComplete") /\
          Base!CompilationInfoComplete(Arg(1), Arg(2))

SettledOnce == Base!SettledOnce
WorkDoneInCallOrder == Base!WorkDoneInCallOrder
EarlierMapsSettleBeforeWorkDone == Base!EarlierMapsSettleBeforeWorkDone
InvalidityContagious == Base!InvalidityContagious
ResourceStateCheckedAtSubmit == Base!ResourceStateCheckedAtSubmit
ResourceStateCheckedAtUse == Base!ResourceStateCheckedAtUse
SubmitCommandBuffersUnique == Base!SubmitCommandBuffersUnique
ErrorScopesFollowSpec == Base!ErrorScopesFollowSpec
LostDeviceGeneratesNoError == Base!LostDeviceGeneratesNoError
TypeOK == Base!TypeOK
AllPromisesSettled == trace_index > Len(Trace) => Base!Called \subseteq Base!Settled
AllUncapturedErrorsDelivered ==
    trace_index > Len(Trace) =>
        \A pair \in uncapturedPending : pair[2] = <<>>
=============================================================================
