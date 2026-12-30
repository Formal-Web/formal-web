---------------------------- MODULE WebGPUTrace ----------------------------
EXTENDS Naturals, Sequences, WebGPUTraceData

VARIABLES calls, settles, owners, invalid, lost, acceptedInvalid,
          dependencies, unusable, destroyed, acceptedUnusable, commandBuffers,
          trace_index

modelVars == <<calls, settles, owners, invalid, lost, acceptedInvalid,
               dependencies, unusable, destroyed, acceptedUnusable,
               commandBuffers>>

Base == INSTANCE WebGPU WITH Promises <- {}, Devices <- {}, Objects <- {}

Arg(n) == Trace[trace_index].event_args[n]
Deps(first) ==
    {Trace[trace_index].event_args[n] :
        n \in first..Len(Trace[trace_index].event_args)}

Step(name) ==
    /\ trace_index <= Len(Trace)
    /\ Trace[trace_index].event = name
    /\ trace_index' = trace_index + 1

Init == Base!Init /\ trace_index = 1

Next ==
    \/ Step("MapAsync") /\ Base!MapAsync(Arg(1), Arg(2))
    \/ Step("OnSubmittedWorkDone") /\ Base!OnSubmittedWorkDone(Arg(1), Arg(2))
    \/ Step("Settle") /\ Base!Settle(Arg(1))
    \/ Step("Create") /\ Base!Create(Arg(1), Arg(2), Deps(4), Arg(3) = "errored")
    \/ Step("Finish") /\ Base!Finish(Arg(1), Arg(2), Deps(4), Arg(3) = "errored")
    \/ Step("State") /\ Arg(2) = "unavailable" /\ Base!SetUnavailable(Arg(1))
    \/ Step("State") /\ Arg(2) = "available" /\ Base!SetAvailable(Arg(1))
    \/ Step("State") /\ Arg(2) = "destroyed" /\ Base!DestroyObject(Arg(1))
    \/ Step("Submit") /\ Base!Submit(Arg(1), Deps(3), Arg(2) = "errored")
    \/ Step("LoseDevice") /\ Base!LoseDevice(Arg(1))

SettledOnce == Base!SettledOnce
WorkDoneInCallOrder == Base!WorkDoneInCallOrder
EarlierMapsSettleBeforeWorkDone == Base!EarlierMapsSettleBeforeWorkDone
InvalidityContagious == Base!InvalidityContagious
ResourceStateCheckedAtSubmit == Base!ResourceStateCheckedAtSubmit
AllPromisesSettled == trace_index > Len(Trace) => Base!Called \subseteq Base!Settled
=============================================================================
