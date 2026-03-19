# Vaporetto Furigana Runtime

This repository is trimmed for a Japanese furigana use case.

## Kept components

- `vaporetto` - runtime tokenizer and reading prediction library
- `manipulate_model` - model trimming and predictor export tool

## Supported workflow

1. Start from an existing Vaporetto model.
2. Trim it to a single reading tag.
3. Optionally export a precompiled predictor.
4. Use `Predictor::predict()` together with `Predictor::visit_single_tag_readings()` at runtime.

## Trim a model to reading-only

```bash
cargo run --release -p manipulate_model -- \
  --model-in path/to/input.model \
  --model-out path/to/reading.model.zst \
  --keep-tag-index 1
```

`--model-in` accepts either a raw Vaporetto `.model` file or a zstd-compressed model.

## Export a precompiled predictor

```bash
cargo run --release -p manipulate_model -- \
  --model-in path/to/reading.model.zst \
  --export-predictor path/to/reading.predictor.bin \
  --predict-tags
```

## Runtime usage

```rust
use std::fs::File;

use vaporetto::{Model, Predictor, Sentence};

let model = Model::read(File::open("reading.model")?)?;
let predictor = Predictor::new(model, true)?;

let mut sentence = Sentence::from_raw("まぁ社長は火星猫だ")?;
predictor.predict(&mut sentence);
predictor.visit_single_tag_readings(&sentence, |start, end, surface, reading| {
    println!("{start}-{end}: {surface} => {}", reading.unwrap_or(""));
})?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Verification

The maintained verification targets are:

```bash
cargo test -p vaporetto --lib
cargo test -p manipulate_model --test retain_single_tag -- --nocapture
```

## License

Licensed under either of:

- Apache License, Version 2.0
- MIT license
