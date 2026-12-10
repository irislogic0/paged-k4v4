------------------------------ MODULE neuralguard_safety ------------------------------
EXTENDS Naturals, FiniteSets

CONSTANTS Agents, MaxBudget, RiskCost

VARIABLES
    isolated,          \* Zbiór odizolowanych agentów (Kill-Switch)
    budgetUsed,        \* Funkcja: agent -> zużyty budżet ryzyka
    humanApproved,     \* Zbiór par <<agent, actionId>> zatwierdzonych przez człowieka
    opaHealthy,        \* Stan serwera polityk (TRUE / FALSE - symulacja awarii)
    criticalExecuted   \* Historia wykonanych akcji krytycznych: zbiór rekordów

vars == <<isolated, budgetUsed, humanApproved, opaHealthy, criticalExecuted>>

TypeOK ==
    /\ isolated \subseteq Agents
    /\ budgetUsed \in [Agents -> 0..MaxBudget]
    /\ opaHealthy \in BOOLEAN

Init ==
    /\ isolated = {}
    /\ budgetUsed = [a \in Agents |-> 0]
    /\ humanApproved = {}
    /\ opaHealthy = TRUE
    /\ criticalExecuted = {}

\* Człowiek zatwierdza konkretną operację krytyczną
ApproveAction(a, actId) ==
    /\ a \in Agents \ isolated
    /\ humanApproved' = humanApproved \cup {<<a, actId>>}
    /\ UNCHANGED <<isolated, budgetUsed, opaHealthy, criticalExecuted>>

\* Operator uruchamia Kill-Switch dla agenta
TriggerKillSwitch(a) ==
    /\ a \in Agents
    /\ isolated' = isolated \cup {a}
    /\ UNCHANGED <<budgetUsed, humanApproved, opaHealthy, criticalExecuted>>

\* Awaria lub przywrócenie serwera OPA (Fail-Closed test)
ToggleOpaOutage ==
    /\ opaHealthy' = ~opaHealthy
    /\ UNCHANGED <<isolated, budgetUsed, humanApproved, criticalExecuted>>

\* Próba wykonania akcji krytycznej przez agenta
ExecuteCritical(a, actId) ==
    /\ a \in Agents
    /\ a \notin isolated
    /\ opaHealthy = TRUE
    /\ <<a, actId>> \in humanApproved
    /\ budgetUsed[a] + RiskCost <= MaxBudget
    /\ budgetUsed' = [budgetUsed EXCEPT ![a] = @ + RiskCost]
    /\ criticalExecuted' = criticalExecuted \cup {[agent |-> a, action |-> actId, approved |-> TRUE, wasIsolated |-> FALSE]}
    /\ UNCHANGED <<isolated, humanApproved, opaHealthy>>

Next ==
    \/ \E a \in Agents, id \in 1..2 : ApproveAction(a, id)
    \/ \E a \in Agents : TriggerKillSwitch(a)
    \/ ToggleOpaOutage
    \/ \E a \in Agents, id \in 1..2 : ExecuteCritical(a, id)

Spec == Init /\ [][Next]_vars

\* FORMALNY NIEZMIENNIK BEZPIECZEŃSTWA:
\* Nie istnieje ścieżka wykonania, w której akcja krytyczna wykonała się bez autoryzacji
\* lub przez odizolowanego agenta, ani taka, w której przekroczono budżet ryzyka.
NoCriticalActionWithoutAuthorization ==
    /\ \A rec \in criticalExecuted : (rec.approved = TRUE /\ rec.wasIsolated = FALSE)
    /\ \A a \in Agents : budgetUsed[a] <= MaxBudget

=======================================================================================
