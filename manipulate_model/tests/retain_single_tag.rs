use std::fs;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use assert_cmd::Command;
use tempfile::tempdir;
use vaporetto::{Model, Predictor, Sentence};

fn fixture_model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("resources")
        .join("model.bin")
}

fn write_fixture_model_zst(path: &Path) {
    let bytes = fs::read(fixture_model_path()).unwrap();
    let file = File::create(path).unwrap();
    let mut encoder = zstd::Encoder::new(file, 19).unwrap();
    encoder.write_all(&bytes).unwrap();
    encoder.finish().unwrap();
}

fn write_fixture_model_raw(path: &Path) {
    fs::copy(fixture_model_path(), path).unwrap();
}

fn read_model_zst(path: &Path) -> Model {
    let file = File::open(path).unwrap();
    let mut decoder = zstd::Decoder::new(file).unwrap();
    Model::read(&mut decoder).unwrap()
}

#[test]
fn keep_tag_index_rewrites_model_to_single_tag() {
    let temp = tempdir().unwrap();
    let input = temp.path().join("input.model.zst");
    let output = temp.path().join("reading-only.model.zst");

    write_fixture_model_zst(&input);

    Command::cargo_bin("manipulate_model")
        .unwrap()
        .args([
            "--model-in",
            input.to_str().unwrap(),
            "--model-out",
            output.to_str().unwrap(),
            "--keep-tag-index",
            "1",
        ])
        .assert()
        .success();

    let model = read_model_zst(&output);
    let predictor = Predictor::new(model, true).unwrap();
    let mut sentence = Sentence::from_raw("まぁ社長は火星猫だ").unwrap();
    predictor.predict(&mut sentence);
    sentence.fill_tags();
    assert_eq!(1, sentence.n_tags());
}

#[test]
fn export_predictor_writes_deserializable_binary() {
    let temp = tempdir().unwrap();
    let input = temp.path().join("input.model.zst");
    let output = temp.path().join("reading.predictor.bin");

    write_fixture_model_zst(&input);

    Command::cargo_bin("manipulate_model")
        .unwrap()
        .args([
            "--model-in",
            input.to_str().unwrap(),
            "--keep-tag-index",
            "1",
            "--export-predictor",
            output.to_str().unwrap(),
            "--predict-tags",
        ])
        .assert()
        .success();

    let mut bytes = vec![];
    File::open(output).unwrap().read_to_end(&mut bytes).unwrap();
    let (predictor, rest) = unsafe { Predictor::deserialize_from_slice_unchecked(&bytes).unwrap() };
    assert!(rest.is_empty());

    let mut sentence = Sentence::from_raw("まぁ良いだろう").unwrap();
    predictor.predict(&mut sentence);
    sentence.fill_tags();
    assert_eq!(1, sentence.n_tags());
}

#[test]
fn keep_tag_index_accepts_raw_model_input() {
    let temp = tempdir().unwrap();
    let input = temp.path().join("input.model");
    let output = temp.path().join("reading-only.model.zst");

    write_fixture_model_raw(&input);

    Command::cargo_bin("manipulate_model")
        .unwrap()
        .args([
            "--model-in",
            input.to_str().unwrap(),
            "--model-out",
            output.to_str().unwrap(),
            "--keep-tag-index",
            "1",
        ])
        .assert()
        .success();

    let model = read_model_zst(&output);
    let predictor = Predictor::new(model, true).unwrap();
    let mut sentence = Sentence::from_raw("まぁ社長は火星猫だ").unwrap();
    predictor.predict(&mut sentence);
    sentence.fill_tags();
    assert_eq!(1, sentence.n_tags());
}
