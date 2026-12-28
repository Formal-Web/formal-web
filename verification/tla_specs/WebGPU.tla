------------------------------- MODULE WebGPU -------------------------------
EXTENDS Naturals, Sequences

CONSTANT MaxOps   \* bound on the number of numbered operations

VARIABLES
    next, kind, settles,                     \* numbering and promise history
    mapState, pending, latest, mapped,       \* content: the buffer
    destroyed, needsFlush,                   \* content
    toBackend, toContent,                    \* the two channels
    held, staged, current, bDestroyed, lost, outstanding,  \* backend
    gpu, callbacks, executed                 \* wgpu and the GPU

vars == <<next, kind, settles, mapState, pending, latest, mapped, destroyed,
          needsFlush, toBackend, toContent, held, staged, current, bDestroyed,
          lost, outstanding, gpu, callbacks, executed>>

Ops == 1..MaxOps
Msg(t, i) == [t |-> t, id |-> i]
Range(s) == {s[i] : i \in 1..Len(s)}
AsWork(s) == [i \in 1..Len(s) |-> Msg("work", s[i])]

Init ==
    /\ next = 1
    /\ kind = [i \in Ops |-> "none"]
    /\ settles = [i \in Ops |-> 0]
    /\ mapState = "unmapped" /\ pending = 0 /\ latest = 0 /\ mapped = 0
    /\ destroyed = FALSE /\ needsFlush = FALSE
    /\ toBackend = <<>> /\ toContent = <<>>
    /\ held = <<>> /\ staged = <<>> /\ current = 0
    /\ bDestroyed = FALSE /\ lost = FALSE /\ outstanding = <<>>
    /\ gpu = <<>> /\ callbacks = <<>> /\ executed = <<>>

---------------------------------------------------------------------------
\* Content

Send(t, i) == toBackend' = Append(toBackend, Msg(t, i))

Number(k) ==
    /\ next <= MaxOps
    /\ next' = next + 1
    /\ kind' = [kind EXCEPT ![next] = k]

\* Settles the pending map promise, if there is one.
SettlePending ==
    settles' = IF pending = 0 THEN settles
               ELSE [settles EXCEPT ![pending] = @ + 1]

Backend == <<held, staged, current, bDestroyed, lost, outstanding,
             gpu, callbacks, executed>>

MapAsync ==
    /\ ~destroyed /\ mapState = "unmapped"
    /\ Number("map")
    /\ mapState' = "pending" /\ pending' = next /\ latest' = next
    /\ Send("MapAsync", next)
    /\ UNCHANGED <<settles, mapped, destroyed, needsFlush, toContent, Backend>>

Release(t) ==
    /\ SettlePending
    /\ mapState' = "unmapped" /\ pending' = 0 /\ mapped' = 0
    /\ Send(t, 0)
    /\ UNCHANGED <<next, kind, latest, needsFlush, toContent, Backend>>

Unmap == mapState # "unmapped" /\ Release("Unmap") /\ UNCHANGED destroyed

Destroy == ~destroyed /\ destroyed' = TRUE /\ Release("Destroy")

Queue(k, t) ==
    /\ Number(k)
    /\ Send(t, next)
    /\ needsFlush' = (needsFlush \/ k = "submit")
    /\ UNCHANGED <<settles, mapState, pending, latest, mapped, destroyed,
                   toContent, Backend>>

EndTask ==
    /\ needsFlush /\ needsFlush' = FALSE
    /\ Send("Flush", 0)
    /\ UNCHANGED <<next, kind, settles, mapState, pending, latest, mapped,
                   destroyed, toContent, Backend>>

ContentReceive ==
    /\ toContent # <<>>
    /\ toContent' = Tail(toContent)
    /\ LET m == Head(toContent) IN
       IF m.t \in {"Mapped", "MapFailed"} /\ m.id = pending THEN
          /\ SettlePending /\ pending' = 0
          /\ mapState' = IF m.t = "Mapped" THEN "mapped" ELSE "unmapped"
          /\ mapped' = IF m.t = "Mapped" THEN m.id ELSE 0
       ELSE IF m.t = "Lost" /\ pending # 0 THEN
          /\ SettlePending /\ pending' = 0
          /\ mapState' = "unmapped" /\ UNCHANGED mapped
       ELSE IF m.t = "Done" THEN
          /\ settles' = [settles EXCEPT ![m.id] = @ + 1]
          /\ UNCHANGED <<mapState, pending, mapped>>
       ELSE UNCHANGED <<settles, mapState, pending, mapped>>   \* stale
    /\ UNCHANGED <<next, kind, latest, destroyed, needsFlush, toBackend, Backend>>

---------------------------------------------------------------------------
\* Backend

Content == <<next, kind, settles, mapState, pending, latest, mapped,
             destroyed, needsFlush>>

\* queue.submit runs staged writes first, then the held command buffers.
Submitted == gpu \o AsWork(staged) \o AsWork(held)
Flush == gpu' = Submitted /\ held' = <<>> /\ staged' = <<>>
Reply(t, i) == toContent' = Append(toContent, Msg(t, i))

BackendReceive ==
    /\ toBackend # <<>>
    /\ toBackend' = Tail(toBackend)
    /\ LET m == Head(toBackend) IN
       CASE m.t = "Submit" ->
              /\ held' = IF lost THEN held ELSE Append(held, m.id)
              /\ UNCHANGED <<staged, gpu, current, bDestroyed, outstanding, toContent>>
         [] m.t = "Write" ->
              \* Held command buffers were submitted before this write was issued.
              /\ IF held # <<>> THEN gpu' = Submitted /\ held' = <<>>
                 ELSE UNCHANGED <<gpu, held>>
              /\ staged' = IF lost THEN <<>>
                           ELSE IF held # <<>> THEN <<m.id>>
                           ELSE Append(staged, m.id)
              /\ UNCHANGED <<current, bDestroyed, outstanding, toContent>>
         [] m.t = "MapAsync" ->
              IF lost \/ bDestroyed THEN
                 /\ Reply("MapFailed", m.id)
                 /\ UNCHANGED <<held, staged, gpu, current, bDestroyed, outstanding>>
              ELSE
                 /\ gpu' = Append(Submitted, Msg("map", m.id))
                 /\ held' = <<>> /\ staged' = <<>> /\ current' = m.id
                 /\ UNCHANGED <<bDestroyed, outstanding, toContent>>
         [] m.t = "WorkDone" ->
              IF lost THEN
                 /\ Reply("Done", m.id)
                 /\ UNCHANGED <<held, staged, gpu, current, bDestroyed, outstanding>>
              ELSE
                 /\ gpu' = Append(Submitted, Msg("done", m.id))
                 /\ held' = <<>> /\ staged' = <<>>
                 /\ outstanding' = Append(outstanding, m.id)
                 /\ UNCHANGED <<current, bDestroyed, toContent>>
         [] m.t = "Unmap" ->
              /\ Flush /\ current' = 0
              /\ UNCHANGED <<bDestroyed, outstanding, toContent>>
         [] m.t = "Destroy" ->
              /\ Flush /\ current' = 0 /\ bDestroyed' = TRUE
              /\ UNCHANGED <<outstanding, toContent>>
         [] m.t = "Flush" ->
              /\ Flush
              /\ UNCHANGED <<current, bDestroyed, outstanding, toContent>>
    /\ UNCHANGED <<Content, lost, callbacks, executed>>

LoseDevice ==
    /\ ~lost /\ lost' = TRUE
    /\ toContent' = Append(toContent, Msg("Lost", 0))
                    \o [i \in 1..Len(outstanding) |-> Msg("Done", outstanding[i])]
    /\ outstanding' = <<>> /\ held' = <<>> /\ staged' = <<>> /\ current' = 0
    /\ UNCHANGED <<Content, toBackend, bDestroyed, gpu, callbacks, executed>>

---------------------------------------------------------------------------
\* wgpu environment: the GPU and the poll thread

GpuStep ==
    /\ gpu # <<>> /\ gpu' = Tail(gpu)
    /\ IF Head(gpu).t = "work"
       THEN executed' = Append(executed, Head(gpu).id) /\ UNCHANGED callbacks
       ELSE callbacks' = Append(callbacks, Head(gpu)) /\ UNCHANGED executed
    /\ UNCHANGED <<Content, toBackend, toContent, held, staged, current,
                   bDestroyed, lost, outstanding>>

Callback ==
    /\ callbacks # <<>> /\ callbacks' = Tail(callbacks)
    /\ LET c == Head(callbacks) IN
       IF lost THEN UNCHANGED <<toContent, outstanding>>
       ELSE IF c.t = "done" THEN
          Reply("Done", c.id) /\ outstanding' = Tail(outstanding)
       ELSE /\ Reply(IF c.id = current THEN "Mapped" ELSE "MapFailed", c.id)
            /\ UNCHANGED outstanding
    /\ UNCHANGED <<Content, toBackend, held, staged, current, bDestroyed,
                   lost, gpu, executed>>

---------------------------------------------------------------------------

Next ==
    \/ MapAsync \/ Unmap \/ Destroy \/ EndTask \/ ContentReceive
    \/ Queue("submit", "Submit")
    \/ Queue("write", "Write")
    \/ Queue("done", "WorkDone")
    \/ BackendReceive \/ LoseDevice \/ GpuStep \/ Callback

Spec ==
    /\ Init /\ [][Next]_vars
    /\ WF_vars(EndTask) /\ WF_vars(ContentReceive) /\ WF_vars(BackendReceive)
    /\ WF_vars(GpuStep) /\ WF_vars(Callback)

---------------------------------------------------------------------------
\* Properties

IsWork(i) == kind[i] \in {"submit", "write"}

SettledAtMostOnce == \A i \in Ops : settles[i] <= 1

MapStateConsistent ==
    /\ (mapState = "pending") = (pending # 0)
    /\ mapState = "mapped" => mapped = latest   \* no stale reply maps

SubmissionOrder ==
    \A i, j \in 1..Len(executed) : i < j => executed[i] < executed[j]

MapSeesEarlierWork ==
    mapState = "mapped" =>
        \A w \in Ops : IsWork(w) /\ w < mapped => w \in Range(executed)

WorkDoneAfterEarlierMaps ==
    \A d, m \in Ops :
        kind[d] = "done" /\ kind[m] = "map" /\ m < d /\ settles[d] = 1
            => settles[m] = 1

WorkDoneSeesEarlierWork ==
    ~lost => \A d, w \in Ops :
        kind[d] = "done" /\ settles[d] = 1 /\ IsWork(w) /\ w < d
            => w \in Range(executed)

PromisesSettle ==
    \A i \in Ops : (kind[i] \in {"map", "done"}) ~> (settles[i] = 1)

HeldWorkDrains == (held # <<>>) ~> (held = <<>>)
=============================================================================
