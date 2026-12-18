import Lake
open Lake DSL

package near_unitary_rfz where
  leanOptions := #[⟨`warningAsError, true⟩]

@[default_target]
lean_lib NearUnitaryRFZ where
  roots := #[`NearUnitaryRFZ]

lean_lib AuditAxioms where
  roots := #[`AuditAxioms]
