------------------------------- MODULE WebGPU -------------------------------
\* The constraints of <https://www.w3.org/TR/webgpu/#asynchrony>.
EXTENDS Naturals, Sequences

CONSTANTS Promises, Devices, Objects

VARIABLES calls, settles, owners, invalid, lost, acceptedInvalid,
          dependencies, unusable, destroyed, acceptedUnusable, commandBuffers

vars == <<calls, settles, owners, invalid, lost, acceptedInvalid,
          dependencies, unusable, destroyed, acceptedUnusable, commandBuffers>>
promiseVars == <<calls, settles>>
objectVars == <<owners, invalid, lost, acceptedInvalid,
                dependencies, unusable, destroyed, acceptedUnusable,
                commandBuffers>>

Range(s) == {s[i] : i \in 1..Len(s)}
Called == {calls[i].promise : i \in 1..Len(calls)}
Settled == Range(settles)
Position(p) == CHOOSE i \in 1..Len(settles) : settles[i] = p

Init ==
    /\ calls = <<>> /\ settles = <<>>
    /\ owners = {} /\ invalid = {} /\ lost = {} /\ acceptedInvalid = {}
    /\ dependencies = {} /\ unusable = {} /\ destroyed = {}
    /\ acceptedUnusable = {} /\ commandBuffers = {}

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#promise-ordering>

Call(kind, p, d) ==
    /\ p \notin Called
    /\ calls' = Append(calls, [kind |-> kind, promise |-> p, device |-> d])
    /\ UNCHANGED <<settles, objectVars>>

MapAsync(p, d) == Call("map", p, d)
OnSubmittedWorkDone(p, d) == Call("workDone", p, d)

Settle(p) ==
    /\ settles' = Append(settles, p)
    /\ UNCHANGED <<calls, objectVars>>

MustPrecede(i, j) ==
    /\ i < j
    /\ calls[i].device = calls[j].device
    /\ calls[j].kind = "workDone"

MaySettle(p) ==
    \E j \in 1..Len(calls) :
        /\ calls[j].promise = p
        /\ p \notin Settled
        /\ \A i \in 1..Len(calls) :
              MustPrecede(i, j) => calls[i].promise \in Settled

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#invalidity>
\* <https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit>

Tainted(d, deps) ==
    \E o \in deps :
        \/ o \in invalid
        \/ \E pair \in owners : pair[1] = o /\ pair[2] # d

Create(o, d, deps, errored) ==
    /\ \A pair \in owners : pair[1] # o
    /\ owners' = owners \cup {<<o, d>>}
    /\ dependencies' = dependencies \cup {<<o, r>> : r \in deps}
    /\ invalid' = IF errored \/ Tainted(d, deps) THEN invalid \cup {o} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(d, deps) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {o} ELSE acceptedInvalid
    /\ UNCHANGED <<lost, unusable, destroyed, acceptedUnusable,
                   commandBuffers, promiseVars>>

Finish(o, d, deps, errored) ==
    /\ \A pair \in owners : pair[1] # o
    /\ owners' = owners \cup {<<o, d>>}
    /\ commandBuffers' = commandBuffers \cup {o}
    /\ dependencies' = dependencies \cup {<<o, r>> : r \in deps}
    /\ invalid' = IF errored \/ Tainted(d, deps) THEN invalid \cup {o} ELSE invalid
    /\ acceptedInvalid' =
          IF Tainted(d, deps) /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup {o} ELSE acceptedInvalid
    /\ UNCHANGED <<lost, unusable, destroyed, acceptedUnusable, promiseVars>>

UsedUnusable(cbs) ==
    \E pair \in dependencies :
        /\ pair[1] \in cbs
        /\ pair[2] \in unusable

Submit(d, cbs, errored) ==
    /\ acceptedInvalid' =
          IF (Tainted(d, cbs) \/ \E cb \in cbs : cb \in invalid)
             /\ ~errored /\ d \notin lost
          THEN acceptedInvalid \cup cbs ELSE acceptedInvalid
    /\ acceptedUnusable' =
          IF UsedUnusable(cbs) /\ ~errored /\ d \notin lost
          THEN acceptedUnusable \cup cbs ELSE acceptedUnusable
    /\ invalid' = invalid \cup cbs
    /\ UNCHANGED <<owners, lost, dependencies, unusable, destroyed,
                   commandBuffers, promiseVars>>

LoseDevice(d) ==
    /\ d \notin lost
    /\ lost' = lost \cup {d}
    /\ UNCHANGED <<owners, invalid, acceptedInvalid, acceptedUnusable,
                   dependencies, unusable, destroyed, commandBuffers,
                   promiseVars>>

---------------------------------------------------------------------------
\* <https://www.w3.org/TR/webgpu/#dom-gpubuffer-destroy>
\* <https://www.w3.org/TR/webgpu/#dom-gputexture-destroy>

SetUnavailable(o) ==
    /\ \E pair \in owners : pair[1] = o
    /\ o \notin destroyed
    /\ unusable' = unusable \cup {o}
    /\ UNCHANGED <<calls, settles, owners, invalid, lost, acceptedInvalid,
                   dependencies, destroyed, acceptedUnusable, commandBuffers>>

SetAvailable(o) ==
    /\ o \notin destroyed
    /\ unusable' = unusable \ {o}
    /\ UNCHANGED <<calls, settles, owners, invalid, lost, acceptedInvalid,
                   dependencies, destroyed, acceptedUnusable, commandBuffers>>

DestroyObject(o) ==
    /\ \E pair \in owners : pair[1] = o
    /\ destroyed' = destroyed \cup {o}
    /\ unusable' = unusable \cup {o}
    /\ UNCHANGED <<calls, settles, owners, invalid, lost, acceptedInvalid,
                   dependencies, acceptedUnusable, commandBuffers>>

---------------------------------------------------------------------------

Next ==
    \/ \E p \in Promises, d \in Devices : MapAsync(p, d) \/ OnSubmittedWorkDone(p, d)
    \/ \E p \in Promises : MaySettle(p) /\ Settle(p)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects, errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ Create(o, d, deps, errored)
    \/ \E o \in Objects, d \in Devices, deps \in SUBSET Objects, errored \in BOOLEAN :
          /\ o \notin deps
          /\ Tainted(d, deps) /\ d \notin lost => errored
          /\ Finish(o, d, deps, errored)
    \/ \E d \in Devices, deps \in SUBSET Objects, errored \in BOOLEAN :
          /\ deps \subseteq commandBuffers
          /\ ((Tainted(d, deps) \/ UsedUnusable(deps)) /\ d \notin lost) => errored
          /\ Submit(d, deps, errored)
    \/ \E d \in Devices : LoseDevice(d)
    \/ \E o \in Objects : SetUnavailable(o) \/ SetAvailable(o) \/ DestroyObject(o)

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

InvalidStaysInvalid == [][invalid \subseteq invalid']_vars
PromisesSettle == \A p \in Promises : (p \in Called) ~> (p \in Settled)
=============================================================================
