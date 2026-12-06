-- Theorems for `contracts/verified-game-studio-v1.yaml`.
--
-- Models magnitude boundary clamping, boss velocity cap conservation,
-- and exact relic conservation in deterministic fixed-timestep simulation.

namespace ProvableContracts.ShareVerify.VerifiedGameStudio

/-- Unsigned magnitude clamp onto `[0, lim]`. -/
def clampMag (lim x : Nat) : Nat :=
  if x ≤ lim then x else lim

/-- Velocity magnitude cap onto `[0, cap]`. -/
def capSpeed (cap v : Nat) : Nat :=
  if v ≤ cap then v else cap

/-- Arena boundary invariant: clamped entity displacement never exceeds `lim`. -/
theorem StudioBounds (lim x : Nat) : clampMag lim x ≤ lim := by
  unfold clampMag
  split
  · assumption
  · exact Nat.le_refl lim

/-- Energy conservation: capped policy velocity never exceeds `cap`. -/
theorem EnergyConservation (cap v : Nat) : capSpeed cap v ≤ cap := by
  unfold capSpeed
  split
  · assumption
  · exact Nat.le_refl cap

/-- Relic conservation: remaining active plus collected relics recover `total`. -/
theorem RelicConservation (active total : Nat) (h : active ≤ total) :
    active + (total - active) = total :=
  Nat.add_sub_of_le h

end ProvableContracts.ShareVerify.VerifiedGameStudio
