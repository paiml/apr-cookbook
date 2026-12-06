-- Theorems for `contracts/sovereign-five-pillar-gate-v1.yaml`.
--
-- Models anti-vacuity rejection on zero counts, unconditional 5-pillar conjunction,
-- and Jidoka fail-closed behavior when a verification tool is missing.

namespace ProvableContracts.ShareVerify.FivePillarGate

/-- Predicate asserting a non-vacuous positive count of checked artifacts. -/
def isNonVacuous (n : Nat) : Bool :=
  decide (0 < n)

/-- Unconditional 5-pillar gate evaluator without short-circuit bypass. -/
def evalFivePillar (p1 p2 p3 p4 p5 : Bool) : Bool :=
  p1 && p2 && p3 && p4 && p5

/-- Anti-vacuity invariant: zero checked artifacts always fail the non-vacuity predicate. -/
theorem AntiVacuityNonEmpty (n : Nat) (h : n = 0) :
    isNonVacuous n = false := by
  subst h
  rfl

/-- Unconditional acceptance: final gate accepts iff all 5 Sovereign pillars pass. -/
theorem UnconditionalAcceptance (p1 p2 p3 p4 p5 : Bool) :
    (evalFivePillar p1 p2 p3 p4 p5 = true) ↔
      (p1 = true ∧ p2 = true ∧ p3 = true ∧ p4 = true ∧ p5 = true) := by
  unfold evalFivePillar
  cases p1 <;> cases p2 <;> cases p3 <;> cases p4 <;> cases p5 <;> decide

/-- Jidoka fail-closed invariant: any missing/false pillar forces overall rejection. -/
theorem FailClosedMissingTool (p1 p2 p3 p4 p5 : Bool) (h : p1 = false) :
    evalFivePillar p1 p2 p3 p4 p5 = false := by
  unfold evalFivePillar
  subst h
  rfl

end ProvableContracts.ShareVerify.FivePillarGate
