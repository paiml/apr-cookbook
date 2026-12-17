//! Property-based falsification suite for `apr_cookbook::ocr` (proptest).
//!
//! Verifies mathematical invariants across hundreds of randomized inputs:
//! - CTC loss non-negativity & finiteness
//! - CTC logit-gradient shift-invariance (`sum_c dL/dZ[t, c] == 0`)
//! - Levenshtein distance metric axioms (identity, symmetry, triangle inequality)
//! - SafeTensors & Vocab parsers never panic on arbitrary bytes/strings
//! - Multi-line screenshot segmenter & model input normalization invariants

use apr_cookbook::ocr::ctc::{ctc_greedy_decode, ctc_loss_and_grad};
use apr_cookbook::ocr::eval::levenshtein;
use apr_cookbook::ocr::model::RecBase;
use apr_cookbook::ocr::synth::{segment_lines, LineImage, LINE_HEIGHT};
use apr_cookbook::ocr::Vocab;
use proptest::prelude::*;

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn ctc_loss_non_negative_and_grad_rows_sum_to_zero(
        t_len in 4usize..10,
        ncls in 4usize..8,
        seed_vals in prop::collection::vec(-3.0_f32..3.0_f32, 80),
        target_len in 1usize..3,
    ) {
        let logits: Vec<f32> = seed_vals.into_iter().cycle().take(t_len * ncls).collect();
        let targets: Vec<usize> = (0..target_len).map(|i| 2 + (i % (ncls - 2))).collect();
        let (loss, grad) = ctc_loss_and_grad(&logits, t_len, ncls, &targets);
        prop_assert!(loss >= 0.0 && loss.is_finite(), "loss={loss}");
        prop_assert_eq!(grad.len(), t_len * ncls);
        for t in 0..t_len {
            let row_sum: f32 = grad[t * ncls..(t + 1) * ncls].iter().sum();
            prop_assert!(row_sum.abs() < 1e-4, "CTC grad row {t} sum={row_sum}");
        }
    }

    #[test]
    fn ctc_greedy_decode_never_panics(
        t_len in 0usize..12,
        seed_vals in prop::collection::vec(-5.0_f32..5.0_f32, 128),
    ) {
        let vocab = Vocab::default_ascii();
        let ncls = vocab.num_classes();
        let logits: Vec<f32> = seed_vals.into_iter().cycle().take(t_len * ncls).collect();
        let (_text, conf) = ctc_greedy_decode(&logits, t_len, ncls, &vocab);
        prop_assert!((0.0..=1.0001).contains(&conf));
    }

    #[test]
    fn levenshtein_satisfies_metric_axioms(
        a in "[a-z0-9:->() ]{0,16}",
        b in "[a-z0-9:->() ]{0,16}",
        c in "[a-z0-9:->() ]{0,16}",
    ) {
        let ab: Vec<char> = a.chars().collect();
        let bb: Vec<char> = b.chars().collect();
        let cb: Vec<char> = c.chars().collect();
        prop_assert_eq!(levenshtein(&ab, &ab), 0);
        prop_assert_eq!(levenshtein(&ab, &bb), levenshtein(&bb, &ab));
        prop_assert!(levenshtein(&ab, &cb) <= levenshtein(&ab, &bb) + levenshtein(&bb, &cb));
    }

    #[test]
    fn safetensors_parser_never_panics_on_fuzz_bytes(
        bytes in prop::collection::vec(any::<u8>(), 0..256),
    ) {
        let _ = RecBase::from_safetensors_bytes(&bytes);
    }

    #[test]
    fn apr_parser_never_panics_on_fuzz_bytes(
        bytes in prop::collection::vec(any::<u8>(), 0..256),
    ) {
        let _ = RecBase::from_apr_bytes(&bytes);
    }

    #[test]
    fn vocab_parser_never_panics_on_fuzz_strings(s in ".*") {
        let _ = Vocab::from_json_str(&s);
    }

    #[test]
    fn model_input_is_bounded_and_aligned(
        width in 4usize..96,
        fill in any::<u8>(),
        auto_invert in any::<bool>(),
    ) {
        let img = LineImage {
            pixels: vec![fill; LINE_HEIGHT * width],
            width,
            height: LINE_HEIGHT,
        };
        let (tensor, w, w_pad) = img.to_model_input(auto_invert);
        prop_assert_eq!(w, width);
        prop_assert_eq!(w_pad % 4, 0);
        prop_assert!(w_pad >= width);
        prop_assert_eq!(tensor.len(), LINE_HEIGHT * w_pad);
        prop_assert!(tensor.iter().all(|&v| (0.0..=1.0).contains(&v)));
    }

    #[test]
    fn segment_lines_never_panics_on_arbitrary_grids(
        width in 1usize..64,
        height in 1usize..64,
        bg in any::<u8>(),
        fg in any::<u8>(),
        band_y in 0usize..32,
    ) {
        let mut gray = vec![bg; width * height];
        if height >= 8 && width >= 8 {
            let y0 = band_y % (height - 4);
            for y in y0..(y0 + 4).min(height) {
                for x in 2..(width - 2).max(2) {
                    gray[y * width + x] = fg;
                }
            }
        }
        let lines = segment_lines(&gray, width, height);
        for line in lines {
            prop_assert_eq!(line.height, LINE_HEIGHT);
            prop_assert!(line.width >= 8);
        }
    }
}
