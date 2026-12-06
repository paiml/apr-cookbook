//! Integration contract tests for Issue #554 Sovereign shareable-artifact & verification recipes.
//!
//! Enforces IIUR headers, zero non-test `.unwrap`/`.expect`/`panic!`/`unsafe`/`#![allow]`,
//! mdbook `{{#include}}` + `SUMMARY.md` integrity, sorry-free Lean 4 proof modules,
//! structured `contracts/binding.yaml` coverage, `kani` harness backing, and live
//! execution of `./scripts/check_sovereign_five_pillar.sh --self-test`.

use provable_contracts::schema::{parse_contract, validate_contract};
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

const RECIPES: &[(&str, &str, &str, &str)] = &[
    (
        "examples/wasm/wasm_verified_share_bundle.rs",
        "book/src/recipes/h-wasm/verified-share-bundle.md",
        "contracts/shareable-wasm-bundle-v1.yaml",
        "lean/ProvableContracts/ShareVerify/WasmShareBundle.lean",
    ),
    (
        "examples/advanced/adv_verified_notebook.rs",
        "book/src/recipes/v-advanced/verified-notebook.md",
        "contracts/verified-notebook-v1.yaml",
        "lean/ProvableContracts/ShareVerify/VerifiedNotebook.lean",
    ),
    (
        "examples/wasm/wasm_verified_game_studio.rs",
        "book/src/recipes/h-wasm/verified-game-studio.md",
        "contracts/verified-game-studio-v1.yaml",
        "lean/ProvableContracts/ShareVerify/VerifiedGameStudio.lean",
    ),
    (
        "examples/advanced/adv_sovereign_five_pillar_gate.rs",
        "book/src/recipes/v-advanced/sovereign-five-pillar-gate.md",
        "contracts/sovereign-five-pillar-gate-v1.yaml",
        "lean/ProvableContracts/ShareVerify/FivePillarGate.lean",
    ),
];

#[derive(Debug, Deserialize)]
struct BindingFile {
    bindings: Vec<BindingEntry>,
}

#[derive(Debug, Deserialize)]
struct BindingEntry {
    contract: String,
    equation: String,
    module_path: Option<String>,
    status: String,
}

#[test]
fn examples_satisfy_iiur_and_zero_prod_hazards() {
    for &(example_rel, _, _, _) in RECIPES {
        let src = fs::read_to_string(root().join(example_rel))
            .unwrap_or_else(|e| panic!("read {example_rel}: {e}"));
        assert!(
            src.contains("Contract:"),
            "{example_rel} missing IIUR Contract:"
        );
        assert!(src.contains("proptest!"), "{example_rel} missing proptest!");
        for fmt in [".apr", ".gguf", ".safetensors"] {
            assert!(
                src.contains(fmt),
                "{example_rel} missing format reference {fmt}"
            );
        }
        assert!(
            src.contains("DOI:") || src.contains("arXiv:"),
            "{example_rel} missing DOI: or arXiv: citation"
        );
        let prod_section = src
            .lines()
            .take_while(|line| line.trim() != "#[cfg(test)]")
            .collect::<Vec<_>>();
        for (idx, line) in prod_section.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.starts_with("//") {
                continue;
            }
            for pat in [
                ".unwrap(",
                ".expect(",
                ".unwrap_or_default(",
                "panic!(",
                "unsafe ",
                "#![allow(",
            ] {
                assert!(
                    !trimmed.contains(pat),
                    "{example_rel}:{} contains forbidden pattern {pat}",
                    idx + 1
                );
            }
        }
    }
}

#[test]
fn mdbook_chapters_include_examples_and_link_from_summary() {
    let summary = fs::read_to_string(root().join("book/src/SUMMARY.md")).expect("read SUMMARY.md");
    let wasm_idx = fs::read_to_string(root().join("book/src/recipes/h-wasm/index.md"))
        .expect("read h-wasm/index.md");
    let adv_idx = fs::read_to_string(root().join("book/src/recipes/v-advanced/index.md"))
        .expect("read v-advanced/index.md");

    for &(example_rel, book_rel, _, _) in RECIPES {
        let chapter_path = root().join(book_rel);
        let md =
            fs::read_to_string(&chapter_path).unwrap_or_else(|e| panic!("read {book_rel}: {e}"));
        let include_token = format!("{{#include ../../../../{example_rel}}}");
        assert!(
            md.contains(&include_token),
            "{book_rel} missing {include_token}"
        );

        let target_from_chapter = chapter_path
            .parent()
            .expect("chapter parent")
            .join(format!("../../../../{example_rel}"));
        assert!(
            target_from_chapter.is_file(),
            "resolved include target missing: {}",
            target_from_chapter.display()
        );

        let summary_suffix = book_rel.strip_prefix("book/src/").expect("book prefix");
        assert!(
            summary.contains(summary_suffix),
            "SUMMARY.md missing {summary_suffix}"
        );

        let file_name = Path::new(book_rel)
            .file_name()
            .and_then(|s| s.to_str())
            .expect("filename");
        if book_rel.contains("h-wasm") {
            assert!(
                wasm_idx.contains(file_name),
                "h-wasm/index.md missing {file_name}"
            );
        } else {
            assert!(
                adv_idx.contains(file_name),
                "v-advanced/index.md missing {file_name}"
            );
        }
    }
}

fn assert_lean_module_sorry_free(lean_root: &str, lean_rel: &str) -> String {
    let lean_src = fs::read_to_string(root().join(lean_rel))
        .unwrap_or_else(|e| panic!("read {lean_rel}: {e}"));
    for line in lean_src.lines() {
        let t = line.trim();
        if t.starts_with("--") || t.starts_with("/-") {
            continue;
        }
        assert!(
            !t.split_whitespace().any(|tok| tok == "sorry"),
            "{lean_rel} uses sorry tactic: {line}"
        );
    }
    assert!(lean_src.contains("/--"), "{lean_rel} missing doc comments");
    let mod_stem = lean_rel
        .strip_prefix("lean/")
        .and_then(|s| s.strip_suffix(".lean"))
        .expect("lean stem")
        .replace('/', ".");
    assert!(
        lean_root.contains(&mod_stem),
        "ProvableContracts.lean missing import {mod_stem}"
    );
    lean_src
}

#[test]
fn contracts_have_proved_lean_bindings_and_kani_harnesses() {
    let bindings_raw =
        fs::read_to_string(root().join("contracts/binding.yaml")).expect("binding.yaml");
    let registry: BindingFile =
        serde_yaml::from_str(&bindings_raw).expect("parse contracts/binding.yaml");
    let kani_src = fs::read_to_string(root().join("kani/src/lib.rs")).expect("kani/src/lib.rs");
    let lean_root = fs::read_to_string(root().join("lean/ProvableContracts.lean"))
        .expect("ProvableContracts.lean");

    for &(example_rel, _, contract_rel, lean_rel) in RECIPES {
        let contract = parse_contract(&root().join(contract_rel))
            .unwrap_or_else(|e| panic!("parse {contract_rel}: {e}"));
        let violations = validate_contract(&contract);
        assert!(
            violations.is_empty(),
            "{contract_rel} failed validate_contract: {violations:?}"
        );
        assert!(
            !contract.equations.is_empty()
                && !contract.proof_obligations.is_empty()
                && contract.falsification_tests.len() >= contract.proof_obligations.len()
                && !contract.kani_harnesses.is_empty(),
            "{contract_rel} incomplete equations/obligations/falsification/kani"
        );

        let lean_src = assert_lean_module_sorry_free(&lean_root, lean_rel);
        let contract_file = Path::new(contract_rel)
            .file_name()
            .and_then(|s| s.to_str())
            .expect("contract filename");
        for (eq_name, eq) in &contract.equations {
            let thm = eq
                .lean_theorem
                .as_deref()
                .unwrap_or_else(|| panic!("{contract_file}:{eq_name} missing lean_theorem"));
            let short_thm = thm.rsplit('.').next().expect("theorem leaf");
            assert!(
                lean_src.contains(&format!("theorem {short_thm}")),
                "{lean_rel} missing theorem {short_thm}"
            );
            assert!(
                registry.bindings.iter().any(|b| {
                    b.contract == contract_file
                        && b.equation == *eq_name
                        && b.status == "implemented"
                        && b.module_path.as_deref().is_some_and(|m| !m.is_empty())
                }),
                "contracts/binding.yaml missing status=implemented binding for {contract_file}:{eq_name}"
            );
        }

        let example_src = fs::read_to_string(root().join(example_rel)).expect("read example");
        for kani in &contract.kani_harnesses {
            let harness = kani.harness.as_deref().unwrap_or_else(|| {
                panic!(
                    "{contract_file} Kani harness {} missing harness path",
                    kani.id
                )
            });
            let fn_name = harness.rsplit("::").next().expect("kani fn");
            assert!(
                kani_src.contains(&format!("pub fn {fn_name}(")),
                "kani/src/lib.rs missing pub fn {fn_name}"
            );
        }
        for ft in &contract.falsification_tests {
            let test_cmd = ft
                .test
                .as_deref()
                .unwrap_or_else(|| panic!("{contract_rel} {} missing test command", ft.id));
            let test_fn = test_cmd.rsplit(" -- ").next().unwrap_or(test_cmd).trim();
            assert!(
                example_src.contains(&format!("fn {test_fn}(")),
                "{contract_rel} {} cites nonexistent test fn '{test_fn}' in {example_rel}",
                ft.id
            );
        }
    }
}

#[test]
fn self_testing_gate_script_executes_and_passes_self_test() {
    let sh_path = root().join("scripts/check_sovereign_five_pillar.sh");
    let sh = fs::read_to_string(&sh_path).expect("read check_sovereign_five_pillar.sh");
    assert!(sh.contains("--self-test"), "missing --self-test flag");
    assert!(
        sh.contains("anti-vacuity refusal"),
        "missing anti-vacuity refusal error path"
    );

    let syntax = Command::new("bash")
        .arg("-n")
        .arg(&sh_path)
        .output()
        .expect("bash -n");
    assert!(
        syntax.status.success(),
        "bash -n failed: {}",
        String::from_utf8_lossy(&syntax.stderr)
    );

    let self_test = Command::new(&sh_path)
        .arg("--self-test")
        .output()
        .expect("run --self-test");
    assert!(
        self_test.status.success(),
        "--self-test failed: {}",
        String::from_utf8_lossy(&self_test.stderr)
    );
}
