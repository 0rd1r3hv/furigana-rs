# Vaporetto Furigana Optimization Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated, reading-only Vaporetto workflow that trims irrelevant tag dimensions, exposes a furigana-oriented prediction path, and exports precompiled predictor assets for PC/mobile lyric rendering.

**Architecture:** Implement in an isolated git worktree so the current checkout stays untouched. First, add pure model-slicing helpers and expose them through `manipulate_model` so a generic model can be rewritten into a reading-only model without retraining. Next, add a single-tag reading visitor in `Predictor` that reuses the existing boundary and tag-scoring logic but skips `Sentence.tags` materialization. Finally, extend the tooling to emit a precompiled predictor asset and document the end-to-end pipeline.

**Tech Stack:** Rust 2021, Cargo workspace, `clap`, `zstd`, `bincode`, existing `vaporetto` model/predictor modules, targeted unit and integration tests.

---

## File Structure

- `vaporetto/src/model.rs` - add pure helpers that retain one tag dimension and slice score vectors safely.
- `vaporetto/src/predictor.rs` - add a single-tag reading visitor API, shared score helpers, and regression tests.
- `vaporetto/src/lib.rs` - update public docs/re-exports if the new reading API needs them.
- `manipulate_model/src/main.rs` - add CLI flags for tag retention and predictor export.
- `manipulate_model/Cargo.toml` - add test-only dependencies for CLI integration coverage if needed.
- `manipulate_model/tests/retain_single_tag.rs` - end-to-end tests for model trimming and predictor export.
- `README.md` - document the reading-only model pipeline and isolated-worktree workflow.
- `README-ja.md` - document the same workflow for Japanese readers.
- `docs/superpowers/specs/2026-03-18-vaporetto-furigana-optimization-design.md` - approved design reference; do not edit unless plan execution uncovers a spec bug.

## Execution Environment

- Use `@superpowers:using-git-worktrees` principles even if the implementation is executed manually.
- Do all code changes in an isolated worktree, not in `D:\projects\comparison\vaporetto`.
- Recommended worktree path: `D:\projects\comparison\_worktrees\vaporetto-furigana`.
- Keep the current checkout clean so unrelated workspace crates are never destabilized while implementing this plan.

## Chunk 1: Isolated Workspace and Reading-Only Model Trimming

### Task 1: Create the isolated worktree and verify the baseline

**Files:**
- Reference: `docs/superpowers/specs/2026-03-18-vaporetto-furigana-optimization-design.md`

- [ ] **Step 1: Create the implementation worktree**

Run:
```bash
git -C D:/projects/comparison/vaporetto worktree add D:/projects/comparison/_worktrees/vaporetto-furigana -b furigana-opt
```
Expected: Git creates a new checkout at `D:/projects/comparison/_worktrees/vaporetto-furigana` on branch `furigana-opt`.

- [ ] **Step 2: Verify the new worktree is clean**

Run:
```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana status --short
```
Expected: no output.

- [ ] **Step 3: Open the approved spec and this plan inside the worktree**

Reference:
```text
D:/projects/comparison/_worktrees/vaporetto-furigana/docs/superpowers/specs/2026-03-18-vaporetto-furigana-optimization-design.md
D:/projects/comparison/_worktrees/vaporetto-furigana/docs/superpowers/plans/2026-03-18-vaporetto-furigana-implementation.md
```
Expected: both documents are available before any code edits start.

### Task 2: Add pure model-slicing helpers in `vaporetto/src/model.rs`

**Files:**
- Modify: `vaporetto/src/model.rs`
- Test: `vaporetto/src/model.rs`

- [ ] **Step 1: Write the failing unit test for retaining a single tag dimension**

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::dict_model::DictModel;
    use crate::ngram_model::{NgramModel, TagNgramData, TagNgramModel, TagWeight};

    #[test]
    fn test_retain_tag_dimension_slices_bias_and_tag_weights() {
        let mut model = Model::new(
            NgramModel(vec![]),
            NgramModel(vec![]),
            DictModel(vec![]),
            0,
            0,
            0,
            vec![TagModel {
                token: "花".into(),
                tags: vec![
                    vec!["名詞".into(), "接尾辞".into()],
                    vec!["ハナ".into(), "バナ".into(), "カ".into()],
                ],
                char_ngram_model: TagNgramModel(vec![TagNgramData {
                    ngram: "花が".into(),
                    weights: vec![TagWeight {
                        rel_position: 0,
                        weights: vec![11, 12, 21, 22, 23],
                    }],
                }]),
                type_ngram_model: TagNgramModel(vec![TagNgramData {
                    ngram: vec![3, 5],
                    weights: vec![TagWeight {
                        rel_position: 0,
                        weights: vec![31, 32, 41, 42, 43],
                    }],
                }]),
                bias: vec![1, 2, 3, 4, 5],
            }],
        );

        model.retain_tag_dimension(1).unwrap();

        let tag_model = &model.0.tag_models[0];
        assert_eq!(
            vec![vec![
                "ハナ".to_string(),
                "バナ".to_string(),
                "カ".to_string(),
            ]],
            tag_model.tags
        );
        assert_eq!(vec![3, 4, 5], tag_model.bias);
        assert_eq!(vec![21, 22, 23], tag_model.char_ngram_model.0[0].weights[0].weights);
        assert_eq!(vec![41, 42, 43], tag_model.type_ngram_model.0[0].weights[0].weights);
    }
}
```

- [ ] **Step 2: Run the targeted test and verify it fails**

Run:
```bash
cargo test -p vaporetto test_retain_tag_dimension_slices_bias_and_tag_weights --lib
```
Expected: FAIL because `retain_tag_dimension` does not exist yet.

- [ ] **Step 3: Implement the minimal model-slicing helpers**

```rust
fn score_spans(tags: &[Vec<String>]) -> Vec<Option<(usize, usize)>> {
    let mut spans = Vec::with_capacity(tags.len());
    let mut offset = 0;
    for candidates in tags {
        if candidates.len() >= 2 {
            let width = candidates.len();
            spans.push(Some((offset, width)));
            offset += width;
        } else {
            spans.push(None);
        }
    }
    spans
}

impl TagModel {
    fn retain_tag_dimension(mut self, keep_idx: usize) -> Result<Self> {
        let spans = score_spans(&self.tags);
        let keep_tags = self
            .tags
            .get(keep_idx)
            .cloned()
            .ok_or_else(|| VaporettoError::invalid_argument("keep_idx", "out of range"))?;
        let keep_span = spans[keep_idx];

        self.bias = slice_score_segment(&self.bias, keep_span);
        for data in &mut self.char_ngram_model.0 {
            for weight in &mut data.weights {
                weight.weights = slice_score_segment(&weight.weights, keep_span);
            }
        }
        for data in &mut self.type_ngram_model.0 {
            for weight in &mut data.weights {
                weight.weights = slice_score_segment(&weight.weights, keep_span);
            }
        }
        self.tags = vec![keep_tags];
        Ok(self)
    }
}

impl Model {
    pub fn retain_tag_dimension(&mut self, keep_idx: usize) -> Result<()> {
        let mut next = Vec::with_capacity(self.0.tag_models.len());
        for tag_model in core::mem::take(&mut self.0.tag_models) {
            next.push(tag_model.retain_tag_dimension(keep_idx)?);
        }
        self.0.tag_models = next;
        Ok(())
    }
}
```

- [ ] **Step 4: Re-run the targeted test and verify it passes**

Run:
```bash
cargo test -p vaporetto test_retain_tag_dimension_slices_bias_and_tag_weights --lib
```
Expected: PASS.

- [ ] **Step 5: Commit the helper layer**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add vaporetto/src/model.rs
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "feat: add single-tag model slicing"
```

### Task 3: Expose the model slicer through `manipulate_model`

**Files:**
- Modify: `manipulate_model/src/main.rs`
- Modify: `manipulate_model/Cargo.toml`
- Create: `manipulate_model/tests/retain_single_tag.rs`

- [ ] **Step 1: Write the failing CLI integration test**

```rust
use assert_cmd::Command;
use std::fs;
use tempfile::tempdir;

#[test]
fn keep_tag_index_rewrites_model_to_single_tag() {
    let temp = tempdir().unwrap();
    let input = temp.path().join("input.model.zst");
    let output = temp.path().join("reading-only.model.zst");

    write_fixture_model(&input);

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

    let model = read_model(&output);
    let predictor = vaporetto::Predictor::new(model, true).unwrap();
    let mut sentence = vaporetto::Sentence::from_raw("花").unwrap();
    predictor.predict(&mut sentence);
    sentence.fill_tags();
    assert_eq!(1, sentence.n_tags());
}
```

- [ ] **Step 2: Run the integration test and verify it fails**

Run:
```bash
cargo test -p manipulate_model --test retain_single_tag keep_tag_index_rewrites_model_to_single_tag -- --nocapture
```
Expected: FAIL because the CLI does not accept `--keep-tag-index` yet.

- [ ] **Step 3: Implement the CLI flag and wire it to `Model::retain_tag_dimension`**

```rust
#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    model_in: PathBuf,
    #[arg(long)]
    model_out: Option<PathBuf>,
    #[arg(long)]
    keep_tag_index: Option<usize>,
    // existing flags stay unchanged
}

if let Some(keep_idx) = args.keep_tag_index {
    model.retain_tag_dimension(keep_idx)?;
}
```

- [ ] **Step 4: Re-run the integration test and verify it passes**

Run:
```bash
cargo test -p manipulate_model --test retain_single_tag keep_tag_index_rewrites_model_to_single_tag -- --nocapture
```
Expected: PASS.

- [ ] **Step 5: Commit the CLI wiring**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add manipulate_model/src/main.rs manipulate_model/Cargo.toml manipulate_model/tests/retain_single_tag.rs
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "feat: add reading-only model trimming cli"
```

## Chunk 2: Reading-Only Prediction API

### Task 4: Add a single-tag reading visitor in `vaporetto/src/predictor.rs`

**Files:**
- Modify: `vaporetto/src/predictor.rs`
- Modify: `vaporetto/src/lib.rs`
- Test: `vaporetto/src/predictor.rs`

- [ ] **Step 1: Write the failing regression test that compares the new API with `fill_tags()`**

```rust
#[cfg(feature = "tag-prediction")]
#[test]
fn test_visit_single_tag_readings_matches_fill_tags() {
    let mut model = create_test_model();
    model.retain_tag_dimension(1).unwrap();
    let predictor = Predictor::new(model, true).unwrap();

    let mut sentence_expected = Sentence::from_raw("この人は地球人だ").unwrap();
    predictor.predict(&mut sentence_expected);
    sentence_expected.fill_tags();
    let expected: Vec<_> = sentence_expected
        .iter_tokens()
        .map(|token| {
            (
                token.start(),
                token.end(),
                token.surface().to_string(),
                token.tags()[0].as_ref().unwrap().to_string(),
            )
        })
        .collect();

    let mut sentence_actual = Sentence::from_raw("この人は地球人だ").unwrap();
    predictor.predict(&mut sentence_actual);
    let mut actual = vec![];
    predictor
        .visit_single_tag_readings(&sentence_actual, |start, end, surface, reading| {
            actual.push((start, end, surface.to_string(), reading.to_string()));
        })
        .unwrap();

    assert_eq!(expected, actual);
}
```

- [ ] **Step 2: Run the targeted test and verify it fails**

Run:
```bash
cargo test -p vaporetto test_visit_single_tag_readings_matches_fill_tags --lib
```
Expected: FAIL because `visit_single_tag_readings` does not exist yet.

- [ ] **Step 3: Implement the minimal visitor API without materializing `Sentence.tags`**

```rust
#[cfg(feature = "tag-prediction")]
pub fn visit_single_tag_readings<'a, F>(
    &'a self,
    sentence: &Sentence<'_, 'a>,
    mut visit: F,
) -> Result<()>
where
    F: FnMut(usize, usize, &'a str, &'a str),
{
    if self.data.n_tags != 1 {
        return Err(VaporettoError::invalid_argument(
            "visit_single_tag_readings",
            "requires a single-tag model",
        ));
    }

    let tag_predictor = self
        .data
        .tag_predictor
        .as_ref()
        .ok_or_else(|| VaporettoError::invalid_argument(
            "visit_single_tag_readings",
            "predictor was created without tag prediction",
        ))?;

    let mut scores = vec![];
    let mut range_start = 0;
    for (i, &boundary) in sentence.boundaries().iter().enumerate() {
        if boundary == CharacterBoundary::WordBoundary {
            visit_reading_for_range(self, sentence, tag_predictor, range_start, i + 1, &mut scores, &mut visit)?;
            range_start = i + 1;
        }
    }
    visit_reading_for_range(self, sentence, tag_predictor, range_start, sentence.as_raw_text().chars().count(), &mut scores, &mut visit)
}
```

- [ ] **Step 4: Add the public doc example for the new API**

```rust
let mut s = Sentence::from_raw("花が咲く").unwrap();
predictor.predict(&mut s);
predictor.visit_single_tag_readings(&s, |start, end, surface, reading| {
    println!("{start}-{end}: {surface} => {reading}");
}).unwrap();
```

- [ ] **Step 5: Re-run the targeted test and verify it passes**

Run:
```bash
cargo test -p vaporetto test_visit_single_tag_readings_matches_fill_tags --lib
```
Expected: PASS.

- [ ] **Step 6: Commit the reading visitor API**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add vaporetto/src/predictor.rs vaporetto/src/lib.rs
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "feat: add reading-only predictor visitor"
```

### Task 5: Add invalid-usage coverage for the reading visitor

**Files:**
- Modify: `vaporetto/src/predictor.rs`
- Test: `vaporetto/src/predictor.rs`

- [ ] **Step 1: Write the failing test for multi-tag rejection**

```rust
#[cfg(feature = "tag-prediction")]
#[test]
fn test_visit_single_tag_readings_rejects_multi_tag_models() {
    let model = create_test_model();
    let predictor = Predictor::new(model, true).unwrap();
    let mut sentence = Sentence::from_raw("この人は地球人だ").unwrap();
    predictor.predict(&mut sentence);

    let err = predictor.visit_single_tag_readings(&sentence, |_, _, _, _| {}).unwrap_err();
    assert!(err.to_string().contains("single-tag model"));
}
```

- [ ] **Step 2: Run the targeted test and verify it fails**

Run:
```bash
cargo test -p vaporetto test_visit_single_tag_readings_rejects_multi_tag_models --lib
```
Expected: FAIL until the API validates `self.data.n_tags` explicitly.

- [ ] **Step 3: Implement the guard rails and clear error text**

```rust
if self.data.n_tags != 1 {
    return Err(VaporettoError::invalid_argument(
        "visit_single_tag_readings",
        "requires a single-tag model",
    ));
}
```

- [ ] **Step 4: Re-run the targeted test and verify it passes**

Run:
```bash
cargo test -p vaporetto test_visit_single_tag_readings_rejects_multi_tag_models --lib
```
Expected: PASS.

- [ ] **Step 5: Commit the guard rails**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add vaporetto/src/predictor.rs
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "test: validate reading visitor preconditions"
```

## Chunk 3: Predictor Asset Export and Documentation

### Task 6: Export a precompiled predictor asset from `manipulate_model`

**Files:**
- Modify: `manipulate_model/src/main.rs`
- Modify: `manipulate_model/tests/retain_single_tag.rs`

- [ ] **Step 1: Write the failing integration test for predictor export**

```rust
#[test]
fn export_predictor_writes_deserializable_binary() {
    let temp = tempdir().unwrap();
    let input = temp.path().join("input.model.zst");
    let output = temp.path().join("reading.predictor.bin");

    write_fixture_model(&input);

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

    let bytes = fs::read(output).unwrap();
    let (_predictor, rest) = unsafe { vaporetto::Predictor::deserialize_from_slice_unchecked(&bytes) }.unwrap();
    assert!(rest.is_empty());
}
```

- [ ] **Step 2: Run the targeted integration test and verify it fails**

Run:
```bash
cargo test -p manipulate_model --test retain_single_tag export_predictor_writes_deserializable_binary -- --nocapture
```
Expected: FAIL because `--export-predictor` and `--predict-tags` are not implemented.

- [ ] **Step 3: Implement predictor export with explicit tag-mode selection**

```rust
#[derive(Parser, Debug)]
struct Args {
    #[arg(long)]
    export_predictor: Option<PathBuf>,
    #[arg(long)]
    predict_tags: bool,
}

if let Some(path) = args.export_predictor {
    let predictor = Predictor::new(model, args.predict_tags)?;
    fs::write(path, predictor.serialize_to_vec()?)?;
}
```

- [ ] **Step 4: Re-run the targeted integration test and verify it passes**

Run:
```bash
cargo test -p manipulate_model --test retain_single_tag export_predictor_writes_deserializable_binary -- --nocapture
```
Expected: PASS.

- [ ] **Step 5: Commit the predictor export path**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add manipulate_model/src/main.rs manipulate_model/tests/retain_single_tag.rs
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "feat: export precompiled predictor assets"
```

### Task 7: Document the isolated furigana workflow in both READMEs

**Files:**
- Modify: `README.md`
- Modify: `README-ja.md`

- [ ] **Step 1: Add the reading-only workflow to `README.md`**

```markdown
### Furigana-only deployment workflow

1. Trim a generic model to a single reading tag:
   `cargo run --release -p manipulate_model -- --model-in in.model.zst --model-out reading.model.zst --keep-tag-index 1`
2. Export a precompiled predictor asset:
   `cargo run --release -p manipulate_model -- --model-in reading.model.zst --export-predictor reading.predictor.bin --predict-tags`
3. At runtime, deserialize the predictor and call `visit_single_tag_readings` after boundary prediction.
```

- [ ] **Step 2: Add the matching Japanese section to `README-ja.md`**

```markdown
### ふりがな専用デプロイ手順

1. 汎用モデルを読みタグだけに絞る。
2. そのモデルから predictor バイナリを生成する。
3. 実行時は predictor をデシリアライズし、`visit_single_tag_readings` を利用する。
```

- [ ] **Step 3: Sanity-check that both docs mention the isolated worktree requirement**

Search for:
```text
_worktrees/vaporetto-furigana
```
Expected: both READMEs point implementers to the isolated-worktree workflow.

- [ ] **Step 4: Commit the docs updates**

```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana add README.md README-ja.md
git -C D:/projects/comparison/_worktrees/vaporetto-furigana commit -m "docs: describe reading-only furigana workflow"
```

### Task 8: Run focused verification before handing the branch back

**Files:**
- Reference: `docs/superpowers/specs/2026-03-18-vaporetto-furigana-optimization-design.md`
- Reference: `docs/superpowers/plans/2026-03-18-vaporetto-furigana-implementation.md`

- [ ] **Step 1: Run the focused library tests**

Run:
```bash
cargo test -p vaporetto --lib
```
Expected: PASS, including the new model-slicing and reading-visitor tests.

- [ ] **Step 2: Run the CLI integration tests**

Run:
```bash
cargo test -p manipulate_model --test retain_single_tag -- --nocapture
```
Expected: PASS.

- [ ] **Step 3: Run a targeted end-to-end smoke command on the trimmed model path**

Run:
```bash
cargo run --release -p manipulate_model -- --model-in path/to/input.model.zst --model-out path/to/reading.model.zst --keep-tag-index 1
```
Expected: command exits successfully and writes a smaller reading-only model.

- [ ] **Step 4: Run the predictor export smoke command**

Run:
```bash
cargo run --release -p manipulate_model -- --model-in path/to/reading.model.zst --export-predictor path/to/reading.predictor.bin --predict-tags
```
Expected: command exits successfully and writes a deserializable predictor asset.

- [ ] **Step 5: Confirm the worktree is clean and ready for review**

Run:
```bash
git -C D:/projects/comparison/_worktrees/vaporetto-furigana status --short
```
Expected: no output.

- [ ] **Step 6: Do the final review using `@superpowers:verification-before-completion` rules**

Checklist:
```text
- No edits landed in the original checkout.
- The trimmed-model path preserves boundary behavior.
- The reading visitor matches `fill_tags()` on single-tag models.
- Predictor export produces bytes that deserialize cleanly.
```
