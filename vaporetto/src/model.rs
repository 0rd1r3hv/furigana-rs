use alloc::string::String;
use alloc::vec::Vec;

#[cfg(feature = "std")]
use std::io::{Read, Write};

use bincode::{Decode, Encode};

use crate::dict_model::{DictModel, WordWeightRecord};
use crate::errors::{Result, VaporettoError};
use crate::ngram_model::{NgramModel, TagNgramModel};
use crate::utils::VecWriter;

/// Magic number.
const MODEL_MAGIC: &[u8] = b"VaporettoTokenizer 0.5.0\n";

// For each token, a model is trained for every tag independently, but the scores of all tags are
// calculated in parallel during prediction.
// Thus, the score array is a concatenation of all classes of all tags.
//
// For example, the following token has 3 POS tags and 3 pronunciation tags, so the score array
// contains 6 items. The predictor picks the tag with the largest score.
//
//   token:   "君"
//   tags:    [["名詞", "代名詞", "接尾辞"], ["クン", "キミ", "ギミ"]]
//   scores:  [    176,     3647,       39,      518,   9346,    126 ]
//
//   results: ["代名詞", "キミ"]
//
// If there is only one tag candidate, the model is not trained.
// In the following example, the predictor determines the first tag without prediction, so the
// score array only contains scores for the second tag.
//
//   token:   "犬"
//   tags:    [["名詞"], ["イヌ", "ケン"]]
//   scores:  [              475,   1563 ]
//
//   results: ["名詞", "ケン"]
/// Internal representation of a tag model.
#[derive(Debug, Decode, Encode)]
pub struct TagModel {
    pub(crate) token: String,
    pub(crate) tags: Vec<Vec<String>>,
    pub(crate) char_ngram_model: TagNgramModel<String>,
    pub(crate) type_ngram_model: TagNgramModel<Vec<u8>>,
    pub(crate) bias: Vec<i32>,
}

fn tag_score_spans(tags: &[Vec<String>]) -> Vec<Option<(usize, usize)>> {
    let mut spans = Vec::with_capacity(tags.len());
    let mut offset = 0;
    for candidates in tags {
        if candidates.len() >= 2 {
            spans.push(Some((offset, candidates.len())));
            offset += candidates.len();
        } else {
            spans.push(None);
        }
    }
    spans
}

fn slice_tag_scores(
    scores: &[i32],
    span: Option<(usize, usize)>,
    total_width: usize,
) -> Result<Vec<i32>> {
    if scores.len() != total_width {
        return Err(VaporettoError::invalid_model(
            "tag score vector has an invalid length",
        ));
    }
    Ok(match span {
        Some((start, width)) => scores[start..start + width].to_vec(),
        None => vec![],
    })
}

fn retain_tag_ngram_model<T>(
    mut model: TagNgramModel<T>,
    span: Option<(usize, usize)>,
    total_width: usize,
) -> Result<TagNgramModel<T>> {
    for data in &mut model.0 {
        for weight in &mut data.weights {
            weight.weights = slice_tag_scores(&weight.weights, span, total_width)?;
        }
    }
    Ok(model)
}

impl TagModel {
    /// Returns the token string.
    pub fn token(&self) -> &str {
        &self.token
    }

    /// Returns the tag candidates.
    pub fn tags(&self) -> &[Vec<String>] {
        &self.tags
    }

    fn retain_tag_dimension(self, keep_idx: usize) -> Result<Self> {
        let spans = tag_score_spans(&self.tags);
        let total_width = spans
            .iter()
            .filter_map(|span| span.map(|(start, width)| start + width))
            .max()
            .unwrap_or(0);
        let keep_tags = self.tags.get(keep_idx).cloned().ok_or_else(|| {
            VaporettoError::invalid_argument("keep_idx", "must be smaller than tag count")
        })?;
        let keep_span = spans[keep_idx];
        Ok(Self {
            token: self.token,
            tags: vec![keep_tags],
            char_ngram_model: retain_tag_ngram_model(
                self.char_ngram_model,
                keep_span,
                total_width,
            )?,
            type_ngram_model: retain_tag_ngram_model(
                self.type_ngram_model,
                keep_span,
                total_width,
            )?,
            bias: slice_tag_scores(&self.bias, keep_span, total_width)?,
        })
    }
}

/// Model data.
#[derive(Debug)]
pub struct Model(pub(crate) ModelData);

#[derive(Debug, Decode, Encode)]
pub struct ModelData {
    pub(crate) char_ngram_model: NgramModel<String>,
    pub(crate) type_ngram_model: NgramModel<Vec<u8>>,
    pub(crate) dict_model: DictModel,
    pub(crate) bias: i32,
    pub(crate) char_window_size: u8,
    pub(crate) type_window_size: u8,
    // Instead of using Map, we use Vec to increase compression ratio and performance.
    pub(crate) tag_models: Vec<TagModel>,
}

impl Model {
    #[cfg(test)]
    pub(crate) const fn new(
        char_ngram_model: NgramModel<String>,
        type_ngram_model: NgramModel<Vec<u8>>,
        dict_model: DictModel,
        bias: i32,
        char_window_size: u8,
        type_window_size: u8,
        tag_models: Vec<TagModel>,
    ) -> Self {
        Self(ModelData {
            char_ngram_model,
            type_ngram_model,
            dict_model,
            bias,
            char_window_size,
            type_window_size,
            tag_models,
        })
    }

    /// Exports the model data into a [`Vec`].
    ///
    /// # Errors
    ///
    /// When bincode generates an error, it will be returned as is.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut wtr = VecWriter(MODEL_MAGIC.to_vec());
        let config = bincode::config::standard();
        bincode::encode_into_writer(&self.0, &mut wtr, config)?;
        Ok(wtr.0)
    }

    /// Exports the model data.
    ///
    /// # Errors
    ///
    /// When bincode generates an error, it will be returned as is.
    #[cfg(feature = "std")]
    pub fn write<W>(&self, mut wtr: W) -> Result<()>
    where
        W: Write,
    {
        wtr.write_all(MODEL_MAGIC)?;
        let config = bincode::config::standard();
        bincode::encode_into_std_write(&self.0, &mut wtr, config)?;
        Ok(())
    }

    /// Creates a model from a slice and returns a tuple of the model and the remaining slice.
    ///
    /// # Errors
    ///
    /// When bincode generates an error, it will be returned as is.
    pub fn read_slice(slice: &[u8]) -> Result<(Self, &[u8])> {
        if &slice[..MODEL_MAGIC.len()] != MODEL_MAGIC {
            return Err(VaporettoError::invalid_model("model version mismatch"));
        }
        let config = bincode::config::standard();
        let (data, size) = bincode::decode_from_slice(&slice[MODEL_MAGIC.len()..], config)?;
        Ok((Self(data), &slice[MODEL_MAGIC.len() + size..]))
    }

    /// Creates a model from a reader.
    ///
    /// # Errors
    ///
    /// When bincode generates an error, it will be returned as is.
    #[cfg(feature = "std")]
    pub fn read<R>(mut rdr: R) -> Result<Self>
    where
        R: Read,
    {
        let mut magic = [0; MODEL_MAGIC.len()];
        rdr.read_exact(&mut magic)?;
        if magic != MODEL_MAGIC {
            return Err(VaporettoError::invalid_model("model version mismatch"));
        }
        let config = bincode::config::standard();
        Ok(Self(bincode::decode_from_std_read(&mut rdr, config)?))
    }

    /// Returns the slice of dictionary words.
    pub fn dictionary(&self) -> &[WordWeightRecord] {
        self.0.dict_model.dictionary()
    }

    /// Replaces the dictionary with the given data.
    pub fn replace_dictionary(&mut self, dict: Vec<WordWeightRecord>) {
        self.0.dict_model = DictModel::new(dict);
    }

    /// Returns the slice of tag models.
    pub fn tag_models(&self) -> &[TagModel] {
        &self.0.tag_models
    }

    /// Retains only one tag dimension in all tag models.
    ///
    /// `keep_idx` is zero-based.
    ///
    /// # Errors
    ///
    /// Returns an error if `keep_idx` is out of range or the model is internally inconsistent.
    pub fn retain_tag_dimension(&mut self, keep_idx: usize) -> Result<()> {
        let mut tag_models = Vec::with_capacity(self.0.tag_models.len());
        for tag_model in core::mem::take(&mut self.0.tag_models) {
            tag_models.push(tag_model.retain_tag_dimension(keep_idx)?);
        }
        self.0.tag_models = tag_models;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::dict_model::DictModel;
    use crate::ngram_model::{TagNgramData, TagWeight};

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
        assert_eq!(
            vec![21, 22, 23],
            tag_model.char_ngram_model.0[0].weights[0].weights
        );
        assert_eq!(
            vec![41, 42, 43],
            tag_model.type_ngram_model.0[0].weights[0].weights
        );
    }
}
