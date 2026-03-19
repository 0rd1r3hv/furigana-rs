# Vaporetto

Vaporetto is the runtime crate kept for the furigana-focused repository layout.

## What stays in this crate

- Runtime tokenization
- Tag prediction
- Reading-only traversal via `Predictor::visit_single_tag_readings`
- Model loading and predictor serialization

## Example

```rust
use std::fs::File;

use vaporetto::{Model, Predictor, Sentence};

let f = File::open("../resources/model.bin")?;
let model = Model::read(f)?;
let predictor = Predictor::new(model, true)?;

let mut sentence = Sentence::from_raw("まぁ社長は火星猫だ")?;
predictor.predict(&mut sentence);
predictor.visit_single_tag_readings(&sentence, |start, end, surface, reading| {
    println!("{start}-{end}: {surface} => {}", reading.unwrap_or(""));
})?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Feature flags

The following features are enabled by default:

- `std` - Uses the standard library. If disabled, it uses the core library instead.
- `cache-type-score` - Enables caching type scores for faster processing.
- `fix-weight-length` - Uses fixed-size arrays for storing scores.
- `tag-prediction` - Enables tag prediction.
- `charwise-pma` - Uses Charwise Daachorse for faster prediction.

The following feature is disabled by default:

- `portable-simd` - Uses the portable SIMD API on nightly Rust.

## Notes for distributed models

If you use zstd-compressed models, decompress them before passing the stream to `Model::read`.

```rust
let reader = zstd::Decoder::new(File::open("path/to/model.bin.zst")?)?;
let model = Model::read(reader)?;
```

## License

Licensed under either of:

- Apache License, Version 2.0
- MIT license
