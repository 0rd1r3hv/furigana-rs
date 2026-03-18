use std::fs;
use std::io::Cursor;
use std::path::Path;
use std::path::PathBuf;

use clap::Parser;
use serde::{Deserialize, Serialize};
use vaporetto::{Model, Predictor, WordWeightRecord};

#[derive(Parser, Debug)]
#[command(about = "A program to manipulate tarined models.")]
struct Args {
    /// Input path of the model file
    #[arg(long)]
    model_in: PathBuf,

    /// Output path of the model file
    #[arg(long)]
    model_out: Option<PathBuf>,

    /// Output a dictionary contained in the model.
    #[arg(long)]
    dump_dict: Option<PathBuf>,

    /// Replace a dictionary if the argument is specified.
    #[arg(long)]
    replace_dict: Option<PathBuf>,

    /// Retains only one tag dimension in the model. This index is zero-based.
    #[arg(long)]
    keep_tag_index: Option<usize>,

    /// Exports a serialized predictor.
    #[arg(long)]
    export_predictor: Option<PathBuf>,

    /// Creates the exported predictor with tag prediction enabled.
    #[arg(long)]
    predict_tags: bool,

    /// The number of workers for zstd (0 means multithreaded will be disabled)
    #[arg(long, default_value = "0")]
    zstd_workers: u32,
}

#[derive(Deserialize, Serialize)]
struct WordWeightRecordFlatten {
    word: String,
    weights: String,
    comment: String,
}

fn load_model(path: &Path) -> Result<Model, Box<dyn std::error::Error>> {
    let bytes = fs::read(path)?;
    if let Ok((model, rest)) = Model::read_slice(&bytes) {
        if rest.is_empty() {
            return Ok(model);
        }
    }
    let mut decoder = zstd::Decoder::new(Cursor::new(bytes))?;
    Ok(Model::read(&mut decoder)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    eprintln!("Loading model file...");
    let mut model = load_model(&args.model_in)?;

    if let Some(keep_idx) = args.keep_tag_index {
        model.retain_tag_dimension(keep_idx)?;
    }

    if let Some(path) = args.dump_dict {
        eprintln!("Saving dictionary file...");
        let file = fs::File::create(path)?;
        let mut wtr = csv::Writer::from_writer(file);
        for data in model.dictionary() {
            let str_weights: Vec<_> = data.get_weights().iter().map(|w| w.to_string()).collect();
            wtr.serialize(WordWeightRecordFlatten {
                word: data.get_word().to_string(),
                weights: str_weights.join(" "),
                comment: data.get_comment().to_string(),
            })?;
        }
    }

    if let Some(path) = args.replace_dict {
        eprintln!("Loading dictionary file...");
        let file = fs::File::open(path)?;
        let mut rdr = csv::Reader::from_reader(file);
        let mut dict = vec![];
        for result in rdr.deserialize() {
            let record: WordWeightRecordFlatten = result?;
            let mut weights = vec![];
            for w in record.weights.split(' ') {
                weights.push(w.parse()?);
            }
            dict.push(WordWeightRecord::new(record.word, weights, record.comment)?);
        }
        model.replace_dictionary(dict);
    }

    if let Some(path) = args.model_out {
        eprintln!("Saving model file...");
        let mut f = zstd::Encoder::new(fs::File::create(path)?, 19)?;
        f.multithread(args.zstd_workers)?;
        model.write(&mut f)?;
        f.finish()?;
    }

    if let Some(path) = args.export_predictor {
        eprintln!("Saving predictor file...");
        let predictor = Predictor::new(model, args.predict_tags)?;
        fs::write(path, predictor.serialize_to_vec()?)?;
    }

    Ok(())
}
