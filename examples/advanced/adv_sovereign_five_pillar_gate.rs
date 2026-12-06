//! # Recipe: Sovereign 5-Pillar Quality Gate
//!
//! Demonstrates an unconditional, Jidoka fail-closed 5-pillar quality gate
//! enforcing anti-vacuity (`0` files / `0` focus nodes = FAIL) across:
//! 1. **100% Line Coverage**: `cargo llvm-cov --fail-under-lines 100` (`total_lines > 0`)
//! 2. **`probador` E2E & WASM Comply**: real routes, WASM boot, non-blank canvas, `C001..=C010`
//! 3. **`pv` + SHACL**: `pv validate`, `pv lint --gate sigma`, and closed-world SHACL (`focus_nodes > 0`)
//! 4. **`pmat comply`**: `pmat comply check` (`0` violations, TDG Grade A)
//! 5. **`bashrs lint`**: strict zero-error/zero-warning lint across all `.sh` scripts (`scripts > 0`)
//!
//! Run `--self-test` to verify planted-defect refusal and anti-vacuity enforcement:
//! `cargo run --example adv_sovereign_five_pillar_gate -- --self-test`
//!
//! Contract: contracts/sovereign-five-pillar-gate-v1.yaml
//!
//! ## Run Command
//! ```bash
//! cargo run --example adv_sovereign_five_pillar_gate
//! ```
//!
//! ## Format Variants
//! ```bash
//! apr run model.apr          # APR native format
//! apr run model.gguf         # GGUF (llama.cpp compatible)
//! apr run model.safetensors  # SafeTensors (HuggingFace)
//! ```
//!
//! ## References
//! - Popper, K. (1959). *The Logic of Scientific Discovery*. Routledge. DOI: 10.4324/9780203994627
//! - Ohno, T. (1988). *Toyota Production System: Beyond Large-Scale Production*. Productivity Press. DOI: 10.4324/9780429273018

use apr_cookbook::prelude::*;
use provable_contracts::ontology::rdf::{Graph, Term, ONT_BASE, RDF_TYPE, XSD_INTEGER};
use provable_contracts::ontology::shapes::{parse_shapes, validate as validate_shapes};
use provable_contracts::schema::{parse_contract_str, validate_contract};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Pillar 1: 100.00% `cargo llvm-cov` line coverage evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoverageEvidence {
    pub tool_available: bool,
    pub files_measured: usize,
    pub covered_lines: usize,
    pub total_lines: usize,
}

/// Pillar 2: `probador` E2E & C001-C010 WASM compliance evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbadorEvidence {
    pub tool_available: bool,
    pub routes_checked: usize,
    pub routes_passed: usize,
    pub canvas_non_blank: bool,
    pub comply_c001_c010_pass: bool,
}

/// Pillar 3: `pv` + SHACL conformance evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PvShaclEvidence {
    pub tool_available: bool,
    pub contracts_checked: usize,
    pub contract_errors: usize,
    pub sigma_gate_pass: bool,
    pub shacl_focus_nodes: usize,
    pub shacl_violations: usize,
}

/// Pillar 4: `pmat comply` evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PmatEvidence {
    pub tool_available: bool,
    pub files_checked: usize,
    pub comply_failures: usize,
    pub tdg_min_grade_a: bool,
}

/// Pillar 5: `bashrs lint` evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BashrsEvidence {
    pub tool_available: bool,
    pub scripts_checked: usize,
    pub errors: usize,
    pub warnings: usize,
}

/// Combined input across all 5 Sovereign pillars.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FivePillarInput {
    pub coverage: CoverageEvidence,
    pub probador: ProbadorEvidence,
    pub pv_shacl: PvShaclEvidence,
    pub pmat: PmatEvidence,
    pub bashrs: BashrsEvidence,
}

/// Gate refusal classification (Jidoka fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PillarStatus {
    Pass,
    AntiVacuityRefusal,
    MissingToolRefusal,
    ThresholdViolation,
}

/// Per-pillar evaluation outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PillarVerdict {
    pub pillar: &'static str,
    pub status: PillarStatus,
    pub detail: String,
}

/// Final unconditional 5-pillar verdict.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GateDecision {
    pub accepted: bool,
    pub pillars: Vec<PillarVerdict>,
    pub receipt_sha256: String,
}

fn check_coverage(c: &CoverageEvidence) -> PillarVerdict {
    if !c.tool_available {
        return PillarVerdict {
            pillar: "1.cargo-llvm-cov",
            status: PillarStatus::MissingToolRefusal,
            detail: "cargo-llvm-cov unavailable (fail-closed)".into(),
        };
    }
    if c.files_measured == 0 || c.total_lines == 0 {
        return PillarVerdict {
            pillar: "1.cargo-llvm-cov",
            status: PillarStatus::AntiVacuityRefusal,
            detail: "0 files or 0 lines measured — vacuous coverage refused".into(),
        };
    }
    if c.covered_lines != c.total_lines {
        return PillarVerdict {
            pillar: "1.cargo-llvm-cov",
            status: PillarStatus::ThresholdViolation,
            detail: format!("coverage {}/{} < 100.00%", c.covered_lines, c.total_lines),
        };
    }
    PillarVerdict {
        pillar: "1.cargo-llvm-cov",
        status: PillarStatus::Pass,
        detail: format!(
            "100.00% ({}/{} lines, {} files)",
            c.covered_lines, c.total_lines, c.files_measured
        ),
    }
}

fn check_probador(p: &ProbadorEvidence) -> PillarVerdict {
    if !p.tool_available {
        return PillarVerdict {
            pillar: "2.probador-e2e",
            status: PillarStatus::MissingToolRefusal,
            detail: "probador unavailable (fail-closed)".into(),
        };
    }
    if p.routes_checked == 0 {
        return PillarVerdict {
            pillar: "2.probador-e2e",
            status: PillarStatus::AntiVacuityRefusal,
            detail: "0 E2E routes checked — vacuous test suite refused".into(),
        };
    }
    if p.routes_passed != p.routes_checked || !p.canvas_non_blank || !p.comply_c001_c010_pass {
        return PillarVerdict {
            pillar: "2.probador-e2e",
            status: PillarStatus::ThresholdViolation,
            detail: format!(
                "routes={}/{}, canvas={}, C001-C010={}",
                p.routes_passed, p.routes_checked, p.canvas_non_blank, p.comply_c001_c010_pass
            ),
        };
    }
    PillarVerdict {
        pillar: "2.probador-e2e",
        status: PillarStatus::Pass,
        detail: format!(
            "{}/{} routes + canvas + C001-C010 PASS",
            p.routes_passed, p.routes_checked
        ),
    }
}

fn check_pv_shacl(s: &PvShaclEvidence) -> PillarVerdict {
    if !s.tool_available {
        return PillarVerdict {
            pillar: "3.pv-shacl",
            status: PillarStatus::MissingToolRefusal,
            detail: "pv unavailable (fail-closed)".into(),
        };
    }
    if s.contracts_checked == 0 || s.shacl_focus_nodes == 0 {
        return PillarVerdict {
            pillar: "3.pv-shacl",
            status: PillarStatus::AntiVacuityRefusal,
            detail: format!(
                "vacuous pv/SHACL check refused (contracts={}, focus_nodes={})",
                s.contracts_checked, s.shacl_focus_nodes
            ),
        };
    }
    if s.contract_errors > 0 || !s.sigma_gate_pass || s.shacl_violations > 0 {
        return PillarVerdict {
            pillar: "3.pv-shacl",
            status: PillarStatus::ThresholdViolation,
            detail: format!(
                "contract_errors={}, sigma={}, shacl_violations={}",
                s.contract_errors, s.sigma_gate_pass, s.shacl_violations
            ),
        };
    }
    PillarVerdict {
        pillar: "3.pv-shacl",
        status: PillarStatus::Pass,
        detail: format!(
            "{} contracts + sigma + {} SHACL focus nodes PASS",
            s.contracts_checked, s.shacl_focus_nodes
        ),
    }
}

fn check_pmat(m: &PmatEvidence) -> PillarVerdict {
    if !m.tool_available {
        return PillarVerdict {
            pillar: "4.pmat-comply",
            status: PillarStatus::MissingToolRefusal,
            detail: "pmat unavailable (fail-closed)".into(),
        };
    }
    if m.files_checked == 0 {
        return PillarVerdict {
            pillar: "4.pmat-comply",
            status: PillarStatus::AntiVacuityRefusal,
            detail: "0 files audited by pmat comply — vacuous pass refused".into(),
        };
    }
    if m.comply_failures > 0 || !m.tdg_min_grade_a {
        return PillarVerdict {
            pillar: "4.pmat-comply",
            status: PillarStatus::ThresholdViolation,
            detail: format!(
                "comply_failures={}, tdg_grade_a={}",
                m.comply_failures, m.tdg_min_grade_a
            ),
        };
    }
    PillarVerdict {
        pillar: "4.pmat-comply",
        status: PillarStatus::Pass,
        detail: format!("{} files Grade A, 0 comply failures", m.files_checked),
    }
}

fn check_bashrs(b: &BashrsEvidence) -> PillarVerdict {
    if !b.tool_available {
        return PillarVerdict {
            pillar: "5.bashrs-lint",
            status: PillarStatus::MissingToolRefusal,
            detail: "bashrs unavailable (fail-closed)".into(),
        };
    }
    if b.scripts_checked == 0 {
        return PillarVerdict {
            pillar: "5.bashrs-lint",
            status: PillarStatus::AntiVacuityRefusal,
            detail: "0 shell scripts checked — vacuous pass refused".into(),
        };
    }
    if b.errors > 0 || b.warnings > 0 {
        return PillarVerdict {
            pillar: "5.bashrs-lint",
            status: PillarStatus::ThresholdViolation,
            detail: format!("errors={}, warnings={}", b.errors, b.warnings),
        };
    }
    PillarVerdict {
        pillar: "5.bashrs-lint",
        status: PillarStatus::Pass,
        detail: format!("{} scripts 0 errors, 0 warnings", b.scripts_checked),
    }
}

/// Evaluate all 5 Sovereign pillars unconditionally (Jidoka stop-the-line).
#[must_use]
pub fn evaluate_five_pillar_gate(input: &FivePillarInput) -> GateDecision {
    let pillars = vec![
        check_coverage(&input.coverage),
        check_probador(&input.probador),
        check_pv_shacl(&input.pv_shacl),
        check_pmat(&input.pmat),
        check_bashrs(&input.bashrs),
    ];
    let accepted = pillars.iter().all(|p| p.status == PillarStatus::Pass);
    let mut canonical = String::new();
    for p in &pillars {
        canonical.push_str(p.pillar);
        canonical.push(':');
        canonical.push_str(match p.status {
            PillarStatus::Pass => "PASS",
            PillarStatus::AntiVacuityRefusal => "ANTI_VACUITY",
            PillarStatus::MissingToolRefusal => "MISSING_TOOL",
            PillarStatus::ThresholdViolation => "THRESHOLD",
        });
        canonical.push(':');
        canonical.push_str(&p.detail);
        canonical.push('\n');
    }
    let digest = Sha256::digest(canonical.as_bytes());
    let mut receipt_sha256 = String::with_capacity(64);
    for b in digest {
        receipt_sha256.push_str(&format!("{b:02x}"));
    }
    GateDecision {
        accepted,
        pillars,
        receipt_sha256,
    }
}

/// Canonical `pv` contract YAML for the 5-Pillar Gate itself.
#[must_use]
pub fn five_pillar_contract_yaml() -> &'static str {
    r#"metadata:
  version: "1.0.0"
  kind: pattern
  description: "Sovereign 5-Pillar Quality Gate with anti-vacuity and Jidoka fail-closed enforcement"
  references:
    - "Popper (1959) Logic of Scientific Discovery"
    - "Ohno (1988) Toyota Production System"
equations:
  anti_vacuity:
    formula: "files > 0 && routes > 0 && contracts > 0 && focus_nodes > 0 && scripts > 0"
    domain: "FivePillarInput"
    codomain: "bool"
  unconditional_meet:
    formula: "accepted == (P1 && P2 && P3 && P4 && P5)"
    domain: "PillarVerdict[5]"
    codomain: "bool"
proof_obligations:
  - type: invariant
    property: "Zero items checked in any pillar fails closed (anti-vacuity)"
    formal: "any_zero_denominator => !accepted"
    tolerance: 0.0
    applies_to: anti_vacuity
  - type: soundness
    property: "Any failing or missing pillar rejects the entire gate"
    formal: "accepted <=> all_five_pass"
    tolerance: 0.0
    applies_to: unconditional_meet
falsification_tests:
  - id: FALSIFY-5PILLAR-001
    rule: "Anti-vacuity on 0 files / 0 focus nodes"
    prediction: "Any zero count yields AntiVacuityRefusal and accepted == false"
    test: "cargo test --example adv_sovereign_five_pillar_gate -- anti_vacuity"
    if_fails: "Gate passed silently on empty corpus"
  - id: FALSIFY-5PILLAR-002
    rule: "Jidoka fail-closed across all 5 pillars"
    prediction: "Every planted defect fails its exact pillar"
    test: "cargo test --example adv_sovereign_five_pillar_gate -- self_test"
    if_fails: "Gate tolerated partial pass or missing tool"
"#
}

/// SHACL Core shape validating non-vacuous 5-pillar RDF gate evidence.
#[must_use]
pub fn five_pillar_shapes_yaml() -> &'static str {
    r#"shapes:
  - id: sovereign-five-pillar-v1
    targetClass: "gate:FivePillarRun"
    closed: true
    ignoredProperties:
      - "rdf:type"
    properties:
      - {path: "gate:filesMeasured", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "gate:routesChecked", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "gate:contractsChecked", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "gate:shaclFocusNodes", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "gate:pmatFilesChecked", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
      - {path: "gate:scriptsChecked", minCount: 1, maxCount: 1, datatype: "xsd:integer", pattern: "^[1-9][0-9]*$"}
"#
}

/// Validate a gate run against in-process `pv` contract + SHACL shape (refusing 0 focus nodes).
pub fn verify_in_process_pv_shacl(input: &FivePillarInput) -> Result<usize> {
    let contract = parse_contract_str(five_pillar_contract_yaml())
        .map_err(|e| CookbookError::invalid_format(format!("pv parse: {e}")))?;
    let cv = validate_contract(&contract);
    if !cv.is_empty() {
        return Err(CookbookError::invalid_format(format!(
            "pv contract errors: {}",
            cv.len()
        )));
    }
    let shapes_doc: serde_yaml::Value = serde_yaml::from_str(five_pillar_shapes_yaml())
        .map_err(|e| CookbookError::invalid_format(format!("shapes yaml: {e}")))?;
    let shapes = parse_shapes("sovereign-five-pillar-v1", &shapes_doc)
        .map_err(|e| CookbookError::invalid_format(format!("parse_shapes: {e}")))?;

    let mut graph = Graph::new();
    let subj = format!("{ONT_BASE}gate/run-1");
    let cls = format!("{ONT_BASE}gate/FivePillarRun");
    let prop = |name: &str| format!("{ONT_BASE}gate/{name}");
    graph.insert(&subj, RDF_TYPE, Term::iri(cls.clone()));
    graph.insert(
        &subj,
        prop("filesMeasured"),
        Term::Literal {
            value: input.coverage.files_measured.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );
    graph.insert(
        &subj,
        prop("routesChecked"),
        Term::Literal {
            value: input.probador.routes_checked.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );
    graph.insert(
        &subj,
        prop("contractsChecked"),
        Term::Literal {
            value: input.pv_shacl.contracts_checked.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );
    graph.insert(
        &subj,
        prop("shaclFocusNodes"),
        Term::Literal {
            value: input.pv_shacl.shacl_focus_nodes.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );
    graph.insert(
        &subj,
        prop("pmatFilesChecked"),
        Term::Literal {
            value: input.pmat.files_checked.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );
    graph.insert(
        &subj,
        prop("scriptsChecked"),
        Term::Literal {
            value: input.bashrs.scripts_checked.to_string(),
            datatype: XSD_INTEGER.into(),
        },
    );

    let focus = graph.instances_of(&cls).len();
    if focus == 0 {
        return Err(CookbookError::invalid_format(
            "anti-vacuity: 0 SHACL focus nodes",
        ));
    }
    let report = validate_shapes(&graph, &shapes);
    if !report.conforms() {
        return Err(CookbookError::invalid_format(format!(
            "SHACL violations: {}",
            report.violations()
        )));
    }
    Ok(focus)
}

/// Baseline passing 5-pillar evidence snapshot.
#[must_use]
pub fn green_baseline() -> FivePillarInput {
    FivePillarInput {
        coverage: CoverageEvidence {
            tool_available: true,
            files_measured: 18,
            covered_lines: 1240,
            total_lines: 1240,
        },
        probador: ProbadorEvidence {
            tool_available: true,
            routes_checked: 12,
            routes_passed: 12,
            canvas_non_blank: true,
            comply_c001_c010_pass: true,
        },
        pv_shacl: PvShaclEvidence {
            tool_available: true,
            contracts_checked: 196,
            contract_errors: 0,
            sigma_gate_pass: true,
            shacl_focus_nodes: 196,
            shacl_violations: 0,
        },
        pmat: PmatEvidence {
            tool_available: true,
            files_checked: 42,
            comply_failures: 0,
            tdg_min_grade_a: true,
        },
        bashrs: BashrsEvidence {
            tool_available: true,
            scripts_checked: 9,
            errors: 0,
            warnings: 0,
        },
    }
}

/// Self-test proving clean baseline passes and 10 planted defects fail closed.
pub fn run_self_test() -> Result<usize> {
    let base = green_baseline();
    let ok = evaluate_five_pillar_gate(&base);
    if !ok.accepted {
        return Err(CookbookError::invalid_format(
            "green baseline unexpectedly failed",
        ));
    }
    let focus = verify_in_process_pv_shacl(&base)?;
    if focus != 1 {
        return Err(CookbookError::invalid_format("expected 1 SHACL focus node"));
    }

    let mut planted: Vec<(&str, &str, PillarStatus, FivePillarInput)> = Vec::new();

    let mut p0_cov_files = base.clone();
    p0_cov_files.coverage.files_measured = 0;
    planted.push((
        "0 coverage files (anti-vacuity)",
        "1.cargo-llvm-cov",
        PillarStatus::AntiVacuityRefusal,
        p0_cov_files,
    ));

    let mut p_cov_99 = base.clone();
    p_cov_99.coverage.covered_lines = 1239;
    planted.push((
        "99.9% coverage (<100%)",
        "1.cargo-llvm-cov",
        PillarStatus::ThresholdViolation,
        p_cov_99,
    ));

    let mut p0_routes = base.clone();
    p0_routes.probador.routes_checked = 0;
    p0_routes.probador.routes_passed = 0;
    planted.push((
        "0 probador routes (anti-vacuity)",
        "2.probador-e2e",
        PillarStatus::AntiVacuityRefusal,
        p0_routes,
    ));

    let mut p_blank_canvas = base.clone();
    p_blank_canvas.probador.canvas_non_blank = false;
    planted.push((
        "blank WASM canvas",
        "2.probador-e2e",
        PillarStatus::ThresholdViolation,
        p_blank_canvas,
    ));

    let mut p0_shacl = base.clone();
    p0_shacl.pv_shacl.shacl_focus_nodes = 0;
    planted.push((
        "0 SHACL focus nodes (anti-vacuity)",
        "3.pv-shacl",
        PillarStatus::AntiVacuityRefusal,
        p0_shacl,
    ));

    let mut p_shacl_viol = base.clone();
    p_shacl_viol.pv_shacl.shacl_violations = 1;
    planted.push((
        "SHACL violation",
        "3.pv-shacl",
        PillarStatus::ThresholdViolation,
        p_shacl_viol,
    ));

    let mut p_missing_pmat = base.clone();
    p_missing_pmat.pmat.tool_available = false;
    planted.push((
        "missing pmat binary",
        "4.pmat-comply",
        PillarStatus::MissingToolRefusal,
        p_missing_pmat,
    ));

    let mut p0_pmat_files = base.clone();
    p0_pmat_files.pmat.files_checked = 0;
    planted.push((
        "0 pmat files (anti-vacuity)",
        "4.pmat-comply",
        PillarStatus::AntiVacuityRefusal,
        p0_pmat_files,
    ));

    let mut p0_scripts = base.clone();
    p0_scripts.bashrs.scripts_checked = 0;
    planted.push((
        "0 shell scripts (anti-vacuity)",
        "5.bashrs-lint",
        PillarStatus::AntiVacuityRefusal,
        p0_scripts,
    ));

    let mut p_bashrs_warn = base;
    p_bashrs_warn.bashrs.warnings = 1;
    planted.push((
        "bashrs warning present",
        "5.bashrs-lint",
        PillarStatus::ThresholdViolation,
        p_bashrs_warn,
    ));

    for (label, expected_pillar, expected_status, case) in &planted {
        let decision = evaluate_five_pillar_gate(case);
        if decision.accepted {
            return Err(CookbookError::invalid_format(format!(
                "self-test MUST-RED case passed silently: {label}"
            )));
        }
        let matched = decision
            .pillars
            .iter()
            .any(|p| p.pillar == *expected_pillar && p.status == *expected_status);
        if !matched {
            return Err(CookbookError::invalid_format(format!(
                "self-test wrong pillar/status for {label}: expected ({expected_pillar}, {expected_status:?}), got {:?}",
                decision.pillars
            )));
        }
    }
    Ok(planted.len() + 1)
}

fn main() -> Result<()> {
    let mut ctx = RecipeContext::new("adv_sovereign_five_pillar_gate")?;
    let self_test_only = std::env::args().any(|a| a == "--self-test");
    let cases = run_self_test()?;
    let decision = evaluate_five_pillar_gate(&green_baseline());

    ctx.record_metric("self_test_cases", cases as i64);
    ctx.record_metric("pillars_passed", decision.pillars.len() as i64);
    ctx.record_string_metric("receipt_sha256", &decision.receipt_sha256);

    for p in &decision.pillars {
        println!("  [PASS] {} — {}", p.pillar, p.detail);
    }
    println!(
        "Sovereign 5-Pillar Gate self-test: PASS ({cases} cases verified, receipt={})",
        &decision.receipt_sha256[..16]
    );
    if !self_test_only {
        ctx.report()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_test_passes_clean_and_refuses_all_planted_defects() {
        main().expect("adv_sovereign_five_pillar_gate main succeeds");
        let count = run_self_test().expect("self-test");
        assert_eq!(count, 11);
    }

    #[test]
    fn anti_vacuity_zero_files_is_explicit_refusal() {
        let mut vacuous = green_baseline();
        vacuous.coverage.files_measured = 0;
        vacuous.probador.routes_checked = 0;
        vacuous.pv_shacl.shacl_focus_nodes = 0;
        vacuous.pmat.files_checked = 0;
        vacuous.bashrs.scripts_checked = 0;
        let dec = evaluate_five_pillar_gate(&vacuous);
        assert!(!dec.accepted);
        for p in &dec.pillars {
            assert_eq!(p.status, PillarStatus::AntiVacuityRefusal);
        }
        assert!(verify_in_process_pv_shacl(&vacuous).is_err());
    }

    #[test]
    fn missing_tools_always_fail_closed() {
        let mut missing = green_baseline();
        missing.coverage.tool_available = false;
        missing.probador.tool_available = false;
        missing.pv_shacl.tool_available = false;
        missing.pmat.tool_available = false;
        missing.bashrs.tool_available = false;
        let dec = evaluate_five_pillar_gate(&missing);
        assert!(!dec.accepted);
        for p in &dec.pillars {
            assert_eq!(p.status, PillarStatus::MissingToolRefusal);
        }
    }
}

#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(100))]

        #[test]
        fn prop_any_missing_or_zero_pillar_rejects_gate(
            cov_files in 0usize..3,
            routes in 0usize..3,
            focus in 0usize..3,
            pmat_files in 0usize..3,
            scripts in 0usize..3,
            contracts in 0usize..3,
            tool_mask in 0u8..32,
            cov_gap in 0usize..2,
        ) {
            let mut input = green_baseline();
            input.coverage.tool_available = (tool_mask & 1) != 0;
            input.coverage.files_measured = cov_files;
            input.coverage.total_lines = 1240;
            input.coverage.covered_lines = 1240 - cov_gap;
            input.probador.tool_available = (tool_mask & 2) != 0;
            input.probador.routes_checked = routes;
            input.probador.routes_passed = routes;
            input.pv_shacl.tool_available = (tool_mask & 4) != 0;
            input.pv_shacl.contracts_checked = contracts;
            input.pv_shacl.shacl_focus_nodes = focus;
            input.pmat.tool_available = (tool_mask & 8) != 0;
            input.pmat.files_checked = pmat_files;
            input.bashrs.tool_available = (tool_mask & 16) != 0;
            input.bashrs.scripts_checked = scripts;
            let dec = evaluate_five_pillar_gate(&input);
            let should_pass = tool_mask == 31
                && cov_gap == 0
                && cov_files > 0
                && routes > 0
                && contracts > 0
                && focus > 0
                && pmat_files > 0
                && scripts > 0;
            prop_assert_eq!(dec.accepted, should_pass);
        }
    }
}
