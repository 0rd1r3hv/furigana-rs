# Vaporetto ふりがなランタイム

このリポジトリは、日本語の furigana 用途に絞って整理した構成です。

## 残している要素

- `vaporetto` - 分かち書きと読み予測のランタイムライブラリ
- `manipulate_model` - モデル裁剪と predictor 書き出し用ツール

## 想定ワークフロー

1. 既存の Vaporetto モデルを用意する。
2. 読みタグ 1 本だけを残したモデルに裁剪する。
3. 必要なら precompiled predictor を生成する。
4. 実行時は `Predictor::predict()` と `Predictor::visit_single_tag_readings()` を使う。

## 読み専用モデルへの裁剪

```bash
cargo run --release -p manipulate_model -- \
  --model-in path/to/input.model \
  --model-out path/to/reading.model.zst \
  --keep-tag-index 1
```

`--model-in` には、raw の Vaporetto `.model` と zstd 圧縮済みモデルの両方を指定できます。

## precompiled predictor の生成

```bash
cargo run --release -p manipulate_model -- \
  --model-in path/to/reading.model.zst \
  --export-predictor path/to/reading.predictor.bin \
  --predict-tags
```

## 実行時の利用例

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

## 維持する検証コマンド

```bash
cargo test -p vaporetto --lib
cargo test -p manipulate_model --test retain_single_tag -- --nocapture
```

## ライセンス

- Apache License, Version 2.0
- MIT license
