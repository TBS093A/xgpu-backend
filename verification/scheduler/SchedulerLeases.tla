---------------------------- MODULE SchedulerLeases ----------------------------
(*
 * Formal TLA+ safety specification for the xGPU scheduler lease protocol.
 *
 * Models a single GPU slot, bounded competing task attempts (1..MaxAttempts),
 * lease allocation, heartbeats, lease expiry, automatic retry, late/duplicate
 * SUCCEEDED callbacks from stale attempts, and allocation billing intervals.
 *
 * Safety invariants verified by TLC:
 *   1. AtMostOneActiveLease      - never more than one active lease holds the GPU
 *   2. OnlyCurrentAttemptPublishes - a stale/expired attempt can never overwrite
 *                                    or publish the task's committed output
 *   3. NoDoubleBilling           - every settled lease interval is billed at most once
 *)

EXTENDS Integers, FiniteSets

CONSTANTS MaxAttempts

ASSUME MaxAttempts \in Nat /\ MaxAttempts >= 2

Attempts == 1..MaxAttempts

VARIABLES
    attemptState,       \* [Attempts -> {"NONE", "ASSIGNED", "RUNNING", "LOST", "SUCCEEDED"}]
    currentAttempt,     \* 0 (none) or attempt id that currently owns the GPU lease
    nextAttempt,        \* next attempt id to allocate (1..MaxAttempts+1)
    publishedBy,        \* 0 (unpublished) or attempt id whose output was accepted
    billedIntervals,    \* set of attempt ids whose usage interval was settled in the ledger
    ledgerCount         \* [Attempts -> Nat] number of times each attempt was billed

vars == <<attemptState, currentAttempt, nextAttempt, publishedBy, billedIntervals, ledgerCount>>

TypeOK ==
    /\ attemptState \in [Attempts -> {"NONE", "ASSIGNED", "RUNNING", "LOST", "SUCCEEDED"}]
    /\ currentAttempt \in 0..MaxAttempts
    /\ nextAttempt \in 1..(MaxAttempts + 1)
    /\ publishedBy \in 0..MaxAttempts
    /\ billedIntervals \subseteq Attempts
    /\ ledgerCount \in [Attempts -> 0..2]

Init ==
    /\ attemptState = [a \in Attempts |-> "NONE"]
    /\ currentAttempt = 0
    /\ nextAttempt = 1
    /\ publishedBy = 0
    /\ billedIntervals = {}
    /\ ledgerCount = [a \in Attempts |-> 0]

\* Scheduler allocates the GPU to the next attempt when no active lease exists and task is unpublished.
Allocate ==
    /\ currentAttempt = 0
    /\ publishedBy = 0
    /\ nextAttempt <= MaxAttempts
    /\ attemptState' = [attemptState EXCEPT ![nextAttempt] = "ASSIGNED"]
    /\ currentAttempt' = nextAttempt
    /\ nextAttempt' = nextAttempt + 1
    /\ UNCHANGED <<publishedBy, billedIntervals, ledgerCount>>

\* Worker transitions an ASSIGNED attempt to RUNNING (heartbeat accepted).
Heartbeat(a) ==
    /\ a = currentAttempt
    /\ attemptState[a] = "ASSIGNED"
    /\ attemptState' = [attemptState EXCEPT ![a] = "RUNNING"]
    /\ UNCHANGED <<currentAttempt, nextAttempt, publishedBy, billedIntervals, ledgerCount>>

\* Lease expires after missed heartbeats: GPU is released and usage interval is settled once.
Expire(a) ==
    /\ a = currentAttempt
    /\ attemptState[a] \in {"ASSIGNED", "RUNNING"}
    /\ attemptState' = [attemptState EXCEPT ![a] = "LOST"]
    /\ currentAttempt' = 0
    /\ IF a \notin billedIntervals THEN
           /\ billedIntervals' = billedIntervals \cup {a}
           /\ ledgerCount' = [ledgerCount EXCEPT ![a] = @ + 1]
       ELSE
           /\ UNCHANGED <<billedIntervals, ledgerCount>>
    /\ UNCHANGED <<nextAttempt, publishedBy>>

\* Active current attempt completes SUCCEEDED: output is published, GPU released, usage settled once.
CompleteCurrent(a) ==
    /\ a = currentAttempt
    /\ attemptState[a] \in {"ASSIGNED", "RUNNING"}
    /\ publishedBy = 0
    /\ attemptState' = [attemptState EXCEPT ![a] = "SUCCEEDED"]
    /\ currentAttempt' = 0
    /\ publishedBy' = a
    /\ IF a \notin billedIntervals THEN
           /\ billedIntervals' = billedIntervals \cup {a}
           /\ ledgerCount' = [ledgerCount EXCEPT ![a] = @ + 1]
       ELSE
           /\ UNCHANGED <<billedIntervals, ledgerCount>>
    /\ UNCHANGED <<nextAttempt>>

\* Stale or duplicate SUCCEEDED callback (e.g. from an already LOST or already SUCCEEDED attempt):
\* Protocol MUST ignore it without changing publishedBy, currentAttempt, or billing ledger.
StaleOrDuplicateCallback(a) ==
    /\ attemptState[a] \in {"LOST", "SUCCEEDED"}
    /\ UNCHANGED vars

Next ==
    \/ Allocate
    \/ \E a \in Attempts :
           \/ Heartbeat(a)
           \/ Expire(a)
           \/ CompleteCurrent(a)
           \/ StaleOrDuplicateCallback(a)

Spec == Init /\ [][Next]_vars

\* --- Safety Invariants -------------------------------------------------------------------------

ActiveLeases == {a \in Attempts : attemptState[a] \in {"ASSIGNED", "RUNNING"}}

AtMostOneActiveLease ==
    /\ Cardinality(ActiveLeases) <= 1
    /\ (currentAttempt = 0 => ActiveLeases = {})
    /\ (currentAttempt /= 0 => ActiveLeases = {currentAttempt})

OnlyCurrentAttemptPublishes ==
    publishedBy /= 0 =>
        /\ attemptState[publishedBy] = "SUCCEEDED"
        /\ \A a \in Attempts : (a /= publishedBy => attemptState[a] /= "SUCCEEDED")

NoDoubleBilling ==
    \A a \in Attempts : ledgerCount[a] <= 1

=============================================================================
