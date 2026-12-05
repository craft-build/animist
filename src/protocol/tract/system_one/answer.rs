//! Readout math shared by the decision families: temperature-scaled softmax,
//! confidence formulas, and answer construction.

use std::collections::BTreeMap;

use serde_json::Value;
use snafu::ensure;

use crate::protocol::{Result, system_one::Answer};

use super::error;

/// Softmax of `scores / temperature`, computed in f64 after subtracting the
/// maximum; non-finite scores are rejected.
pub(super) fn softmax(scores: &[f64], temperature: f64, question: &str) -> Result<Vec<f64>> {
    ensure!(
        scores.iter().all(|score| score.is_finite()),
        error::NonFiniteScoresSnafu { question }
    );
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps = scores
        .iter()
        .map(|score| ((score - max) / temperature).exp())
        .collect::<Vec<_>>();
    let sum = exps.iter().sum::<f64>();
    Ok(exps.into_iter().map(|exp| exp / sum).collect())
}

/// Sigmoid, the openjev yes/no calibration's output.
pub(super) fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// openjev choice confidence: `(max p − 1/k) / (1 − 1/k)`; one option reads
/// as certain.
pub(super) fn margin_confidence(probabilities: &[f64]) -> f64 {
    let Some(max) = probabilities.iter().copied().reduce(f64::max) else {
        return 1.0;
    };
    if probabilities.len() == 1 {
        return 1.0;
    }
    let uniform = 1.0 / float(probabilities.len());
    ((max - uniform) / (1.0 - uniform)).max(0.0)
}

/// openjev score confidence: one minus the expected distance from the most
/// likely level, relative to a uniform answer.
pub(super) fn distance_confidence(probabilities: &[f64]) -> f64 {
    if probabilities.len() == 1 {
        return 1.0;
    }
    let mode = argmax(probabilities);
    let distance = probabilities
        .iter()
        .enumerate()
        .map(|(level, probability)| probability * float(level.abs_diff(mode)))
        .sum::<f64>();
    let center = float(probabilities.len() - 1) / 2.0;
    let uniform_distance = (0..probabilities.len())
        .map(|level| (float(level) - center).abs())
        .sum::<f64>()
        / float(probabilities.len());
    (1.0 - distance / uniform_distance).max(0.0)
}

/// d3 and laya confidence: `1 − H / log k` clamped to `[0, 1]`; fewer than
/// two options read as certain.
pub(super) fn entropy_confidence(probabilities: &[f64]) -> f64 {
    if probabilities.len() < 2 {
        return 1.0;
    }
    let entropy = probabilities
        .iter()
        .filter(|probability| **probability > 0.0)
        .map(|probability| -probability * probability.ln())
        .sum::<f64>();
    (1.0 - entropy / float(probabilities.len()).ln()).clamp(0.0, 1.0)
}

/// Expected zero-based level index.
pub(super) fn expected_score(probabilities: &[f64]) -> f64 {
    probabilities
        .iter()
        .enumerate()
        .map(|(level, probability)| float(level) * probability)
        .sum()
}

pub(super) fn choice_answer(keys: &[String], probabilities: &[f64], confidence: f64) -> Answer {
    Answer::Choice {
        choice: keys[argmax(probabilities)].clone(),
        probabilities: keys
            .iter()
            .cloned()
            .zip(probabilities)
            .map(|(key, probability)| (key, *probability))
            .collect(),
        confidence,
    }
}

pub(super) fn score_answer(legend: Vec<Value>, probabilities: &[f64], confidence: f64) -> Answer {
    Answer::Score {
        score: expected_score(probabilities),
        legend: legend
            .into_iter()
            .enumerate()
            .map(|(level, text)| (level_key(level), text))
            .collect::<BTreeMap<_, _>>(),
        probabilities: probabilities
            .iter()
            .enumerate()
            .map(|(level, probability)| (level_key(level), *probability))
            .collect(),
        confidence,
    }
}

pub(super) fn noul_answer(noul: f64) -> Answer {
    Answer::Noul { noul }
}

/// Counts and level indices as `f64`; `usize` has no direct `From`.
fn float(value: usize) -> f64 {
    u32::try_from(value).map_or(f64::MAX, f64::from)
}

fn level_key(level: usize) -> u32 {
    u32::try_from(level).unwrap_or(u32::MAX)
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, value) in values.iter().enumerate().skip(1) {
        if *value > values[best] {
            best = index;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "panicking assertions fail the test")]

    use serde_json::json;

    use crate::protocol::system_one::Answer;

    use super::{
        choice_answer, distance_confidence, entropy_confidence, expected_score, margin_confidence,
        noul_answer, score_answer, sigmoid, softmax,
    };

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }

    #[test]
    fn softmax_scales_logits_by_temperature() {
        let hot = softmax(&[2.0, 0.0], 1.0, "q").unwrap();
        let e2 = 2.0_f64.exp();
        close(hot[0], e2 / (e2 + 1.0));
        close(hot[1], 1.0 / (e2 + 1.0));
        let warm = softmax(&[2.0, 0.0], 2.0, "q").unwrap();
        close(warm[0], 1.0 / (1.0 + (-1.0_f64).exp()));
        close(warm[1], 0.268_941_421);
        close(softmax(&[3.0], 1.0, "q").unwrap()[0], 1.0);
        assert!(softmax(&[f64::NAN, 0.0], 1.0, "q").is_err());
    }

    #[test]
    fn margin_confidence_measures_the_lead_over_uniform() {
        close(margin_confidence(&[0.8, 0.2]), 0.6);
        close(margin_confidence(&[0.25, 0.25, 0.25, 0.25]), 0.0);
        close(
            margin_confidence(&[0.1, 0.1, 0.8]),
            (0.8 - 1.0 / 3.0) / (2.0 / 3.0),
        );
        close(margin_confidence(&[1.0]), 1.0);
    }

    #[test]
    fn distance_confidence_is_one_minus_expected_distance() {
        close(distance_confidence(&[0.5, 0.5]), 0.0);
        close(distance_confidence(&[1.0, 0.0]), 1.0);
        close(distance_confidence(&[0.2, 0.6, 0.2]), 0.4);
        close(distance_confidence(&[0.0, 0.0, 1.0, 0.0]), 1.0);
        close(distance_confidence(&[0.5, 0.5, 0.0, 0.0]), 0.5);
        close(distance_confidence(&[1.0]), 1.0);
    }

    #[test]
    fn entropy_confidence_is_normalized_negentropy() {
        close(entropy_confidence(&[0.5, 0.5]), 0.0);
        close(entropy_confidence(&[1.0, 0.0]), 1.0);
        close(entropy_confidence(&[0.8, 0.2]), 0.278_071_905);
        close(entropy_confidence(&[1.0]), 1.0);
        close(entropy_confidence(&[0.2, 0.6, 0.2]), 0.135_026_479);
    }

    #[test]
    fn expected_score_and_sigmoid_match_hand_computation() {
        close(expected_score(&[0.2, 0.6, 0.2]), 1.0);
        close(expected_score(&[0.5, 0.25, 0.25]), 0.75);
        close(sigmoid(0.0), 0.5);
        let p_yes = 0.8_f64.clamp(1e-4, 1.0 - 1e-4);
        close(
            sigmoid((p_yes / (1.0 - p_yes)).ln() / 1.829_074),
            0.680_902_281,
        );
    }

    #[test]
    fn answers_carry_their_probabilities_and_legends() {
        let keys = ["a".to_owned(), "b".to_owned()];
        let Answer::Choice {
            choice,
            probabilities,
            confidence,
        } = choice_answer(&keys, &[0.25, 0.75], 0.5)
        else {
            panic!("choice answer");
        };
        assert_eq!(choice, "b");
        assert_eq!(probabilities["a"], 0.25);
        assert_eq!(confidence, 0.5);
        let Answer::Score {
            score,
            legend,
            probabilities,
            ..
        } = score_answer(vec![json!("low"), json!(2)], &[0.75, 0.25], 0.1)
        else {
            panic!("score answer");
        };
        close(score, 0.25);
        assert_eq!(legend[&0], json!("low"));
        assert_eq!(legend[&1], json!(2));
        assert_eq!(probabilities[&1], 0.25);
        let Answer::Noul { noul } = noul_answer(0.9) else {
            panic!("noul answer");
        };
        close(noul, 0.9);
    }
}
