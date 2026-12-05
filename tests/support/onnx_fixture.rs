//! Hand-encoded ONNX and tokenizer fixtures; no protobuf dependency.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    fmt, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::json;

/// Batch or sequence axis of a fixture graph.
#[derive(Debug, Clone, Copy)]
pub(super) enum Dim {
    Symbolic(&'static str),
    Fixed(i64),
}

/// A unique scratch directory under the temp dir, removed on drop.
pub(super) struct Scratch {
    path: PathBuf,
}

impl Scratch {
    pub(super) fn new(tag: &str) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let unique = format!(
            "animist-tract-{tag}-{}-{nanos}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("scratch directory is creatable");
        Self { path }
    }

    pub(super) fn path(&self) -> &Path {
        &self.path
    }
}

impl fmt::Debug for Scratch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scratch").field("path", &self.path).finish()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// `ONNX` `TensorProto.DataType` values used by the fixture.
const DATA_TYPE_FLOAT: u64 = 1;
const DATA_TYPE_INT64: u64 = 7;
const DATA_TYPE_BOOL: u64 = 9;
/// `AttributeProto.AttributeType.INT`.
const ATTRIBUTE_TYPE_INT: u64 = 2;
const IR_VERSION: u64 = 8;
const OPSET_VERSION: u64 = 13;

/// Special tokens every decision fixture tokenizer starts with.
pub(super) const DECISION_SPECIALS: [&str; 5] = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];

/// One node of a fixture graph.
struct Node {
    op: &'static str,
    inputs: Vec<Cow<'static, str>>,
    outputs: Vec<Cow<'static, str>>,
    axis: Option<i64>,
}

/// One f32 or i64 initializer.
enum Initializer {
    Floats {
        name: &'static str,
        dims: Vec<i64>,
        values: Vec<f32>,
    },
    Ints {
        name: &'static str,
        dims: Vec<i64>,
        values: Vec<i64>,
    },
}

impl Initializer {
    fn elem_type(&self) -> u64 {
        match self {
            Self::Floats { .. } => DATA_TYPE_FLOAT,
            Self::Ints { .. } => DATA_TYPE_INT64,
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Floats { name, .. } | Self::Ints { name, .. } => name,
        }
    }

    fn dims(&self) -> &[i64] {
        match self {
            Self::Floats { dims, .. } | Self::Ints { dims, .. } => dims,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        match self {
            Self::Floats { values, .. } => {
                let mut raw = Vec::with_capacity(values.len() * 4);
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                raw
            }
            Self::Ints { values, .. } => {
                let mut raw = Vec::with_capacity(values.len() * 8);
                for value in values {
                    raw.extend_from_slice(&value.to_le_bytes());
                }
                raw
            }
        }
    }
}

/// A graph in the shape the ONNX protobuf encodes it.
struct Graph {
    name: &'static str,
    nodes: Vec<Node>,
    initializers: Vec<Initializer>,
    inputs: Vec<(&'static str, u64, Vec<Dim>)>,
    outputs: Vec<(&'static str, u64, Vec<Dim>)>,
}

impl Graph {
    fn write(&self, path: &Path) {
        let mut graph = Proto::default();
        graph.string(2, self.name);
        for node in &self.nodes {
            let mut proto = Proto::default();
            for input in &node.inputs {
                proto.string(1, input);
            }
            for output in &node.outputs {
                proto.string(2, output);
            }
            proto.string(3, &node.outputs[0]);
            proto.string(4, node.op);
            if let Some(axis) = node.axis {
                let mut attribute = Proto::default();
                attribute.string(1, "axis");
                attribute.varint(20, ATTRIBUTE_TYPE_INT);
                attribute.varint(3, u64::try_from(axis).expect("fixture axes are positive"));
                proto.message(5, &attribute);
            }
            graph.message(1, &proto);
        }
        for initializer in &self.initializers {
            let mut proto = Proto::default();
            for dim in initializer.dims() {
                proto.varint(1, u64::try_from(*dim).expect("fixture dims are positive"));
            }
            proto.varint(2, initializer.elem_type());
            proto.string(8, initializer.name());
            let bytes = initializer.bytes();
            proto.bytes(9, &bytes);
            graph.message(5, &proto);
        }
        for (name, elem_type, dims) in &self.inputs {
            graph.message(11, &value_info(name, *elem_type, dims));
        }
        for (name, elem_type, dims) in &self.outputs {
            graph.message(12, &value_info(name, *elem_type, dims));
        }
        let mut opset = Proto::default();
        opset.string(1, "");
        opset.varint(2, OPSET_VERSION);
        let mut model = Proto::default();
        model.varint(1, IR_VERSION);
        model.string(2, "animist-fixture");
        model.message(7, &graph);
        model.message(8, &opset);
        fs::write(path, model.0).expect("fixture directory is writable");
    }
}

fn floats(name: &'static str, rows: &[impl AsRef<[f32]>]) -> Initializer {
    let width = rows.first().map_or(0, |row| row.as_ref().len());
    Initializer::Floats {
        name,
        dims: vec![
            i64::try_from(rows.len()).expect("rows fit i64"),
            i64::try_from(width).expect("width fits i64"),
        ],
        values: rows
            .iter()
            .flat_map(|row| row.as_ref().iter().copied())
            .collect(),
    }
}

/// Writes an encoder whose graph is `Gather(table, input_ids, axis=0)`, so
/// `last_hidden_state[row, position] == table[input_ids[row, position]]`.
pub(super) fn write_lookup_encoder(
    dir: &Path,
    table: &[[f32; 4]],
    batch: Dim,
    sequence: Dim,
) -> PathBuf {
    let table: Vec<&[f32]> = table.iter().map(<[f32; 4]>::as_slice).collect();
    Graph {
        name: "lookup_encoder",
        nodes: vec![Node {
            op: "Gather",
            inputs: vec![Cow::Borrowed("table"), Cow::Borrowed("input_ids")],
            outputs: vec![Cow::Borrowed("last_hidden_state")],
            axis: Some(0),
        }],
        initializers: vec![floats("table", &table)],
        inputs: vec![("input_ids", DATA_TYPE_INT64, vec![batch, sequence])],
        outputs: vec![(
            "last_hidden_state",
            DATA_TYPE_FLOAT,
            vec![batch, sequence, Dim::Fixed(4)],
        )],
    }
    .written(dir, "lookup-encoder.onnx")
}

/// Writes a lookup language model: `input_ids [batch, sequence]` (plus an
/// unused `attention_mask` when `mask` is set) → `logits [batch, sequence,
/// vocab]`, where `logits[b, s] == table[input_ids[b, s]]`.
pub(super) fn write_lookup_lm(
    dir: &Path,
    table: &[impl AsRef<[f32]>],
    batch: Dim,
    sequence: Dim,
    mask: bool,
) -> PathBuf {
    let width = Dim::Fixed(i64::try_from(table[0].as_ref().len()).expect("width fits i64"));
    let mut inputs = vec![("input_ids", DATA_TYPE_INT64, vec![batch, sequence])];
    if mask {
        inputs.push(("attention_mask", DATA_TYPE_INT64, vec![batch, sequence]));
    }
    Graph {
        name: "lookup_lm",
        nodes: vec![Node {
            op: "Gather",
            inputs: vec![Cow::Borrowed("table"), Cow::Borrowed("input_ids")],
            outputs: vec![Cow::Borrowed("logits")],
            axis: Some(0),
        }],
        initializers: vec![floats("table", table)],
        inputs,
        outputs: vec![("logits", DATA_TYPE_FLOAT, vec![batch, sequence, width])],
    }
    .written(dir, "model.onnx")
}

/// Writes a lookup language model whose graph also pools its own last row:
/// `input_ids [batch, sequence]` → `logits [batch, vocab]` holding the
/// `table` row of each prompt's final token.
pub(super) fn write_last_row_lm(
    dir: &Path,
    table: &[impl AsRef<[f32]>],
    batch: Dim,
    sequence: i64,
    mask: bool,
) -> PathBuf {
    let width = Dim::Fixed(i64::try_from(table[0].as_ref().len()).expect("width fits i64"));
    let mut inputs = vec![(
        "input_ids",
        DATA_TYPE_INT64,
        vec![batch, Dim::Fixed(sequence)],
    )];
    if mask {
        inputs.push((
            "attention_mask",
            DATA_TYPE_INT64,
            vec![batch, Dim::Fixed(sequence)],
        ));
    }
    Graph {
        name: "last_row_lm",
        nodes: vec![
            Node {
                op: "Gather",
                inputs: vec![Cow::Borrowed("table"), Cow::Borrowed("input_ids")],
                outputs: vec![Cow::Borrowed("hidden")],
                axis: Some(0),
            },
            Node {
                op: "Gather",
                inputs: vec![Cow::Borrowed("hidden"), Cow::Borrowed("last")],
                outputs: vec![Cow::Borrowed("row")],
                axis: Some(1),
            },
            Node {
                op: "Squeeze",
                inputs: vec![Cow::Borrowed("row"), Cow::Borrowed("axes")],
                outputs: vec![Cow::Borrowed("logits")],
                axis: None,
            },
        ],
        initializers: vec![
            floats("table", table),
            Initializer::Ints {
                name: "last",
                dims: vec![1],
                values: vec![sequence - 1],
            },
            Initializer::Ints {
                name: "axes",
                dims: vec![1],
                values: vec![1],
            },
        ],
        inputs,
        outputs: vec![("logits", DATA_TYPE_FLOAT, vec![batch, width])],
    }
    .written(dir, "model.onnx")
}

/// Writes a lookup language model that pools its own first row:
/// `input_ids [batch, sequence]` (no fixed length, plus an unused
/// `attention_mask` when `mask` is set) → `logits [batch, vocab]` holding the
/// `table` row of each prompt's first token, so padding is observable.
pub(super) fn write_first_row_lm(
    dir: &Path,
    table: &[impl AsRef<[f32]>],
    batch: Dim,
    sequence: Dim,
    mask: bool,
) -> PathBuf {
    let width = Dim::Fixed(i64::try_from(table[0].as_ref().len()).expect("width fits i64"));
    let mut inputs = vec![("input_ids", DATA_TYPE_INT64, vec![batch, sequence])];
    if mask {
        inputs.push(("attention_mask", DATA_TYPE_INT64, vec![batch, sequence]));
    }
    Graph {
        name: "first_row_lm",
        nodes: vec![
            Node {
                op: "Gather",
                inputs: vec![Cow::Borrowed("table"), Cow::Borrowed("input_ids")],
                outputs: vec![Cow::Borrowed("hidden")],
                axis: Some(0),
            },
            Node {
                op: "Gather",
                inputs: vec![Cow::Borrowed("hidden"), Cow::Borrowed("first")],
                outputs: vec![Cow::Borrowed("row")],
                axis: Some(1),
            },
            Node {
                op: "Squeeze",
                inputs: vec![Cow::Borrowed("row"), Cow::Borrowed("axes")],
                outputs: vec![Cow::Borrowed("logits")],
                axis: None,
            },
        ],
        initializers: vec![
            floats("table", table),
            Initializer::Ints {
                name: "first",
                dims: vec![1],
                values: vec![0],
            },
            Initializer::Ints {
                name: "axes",
                dims: vec![1],
                values: vec![1],
            },
        ],
        inputs,
        outputs: vec![("logits", DATA_TYPE_FLOAT, vec![batch, width])],
    }
    .written(dir, "model.onnx")
}

/// Writes a marker scorer: `input_ids`, `attention_mask`, `marker_pos
/// [batch, options]`, `marker_mask [batch, options]`, and `qtype [batch]`
/// → `logits [batch, options]`, where `logits[b, k] == by_type[qtype[b]]
/// [marker_pos[b, k]]` for real markers and `-1e4` otherwise.
pub(super) fn write_marker_scorer(
    dir: &Path,
    by_type: &[impl AsRef<[f32]>],
    batch: Dim,
    options: Dim,
) -> PathBuf {
    let positions =
        Dim::Fixed(i64::try_from(by_type[0].as_ref().len()).expect("positions fit i64"));
    Graph {
        name: "marker_scorer",
        nodes: vec![
            Node {
                op: "Gather",
                inputs: vec![Cow::Borrowed("by_type"), Cow::Borrowed("qtype")],
                outputs: vec![Cow::Borrowed("typed")],
                axis: Some(0),
            },
            Node {
                op: "GatherElements",
                inputs: vec![Cow::Borrowed("typed"), Cow::Borrowed("marker_pos")],
                outputs: vec![Cow::Borrowed("picked")],
                axis: Some(1),
            },
            Node {
                op: "Where",
                inputs: vec![
                    Cow::Borrowed("marker_mask"),
                    Cow::Borrowed("picked"),
                    Cow::Borrowed("masked"),
                ],
                outputs: vec![Cow::Borrowed("logits")],
                axis: None,
            },
        ],
        initializers: vec![floats("by_type", by_type), floats("masked", &[[-1e4]])],
        inputs: vec![
            ("input_ids", DATA_TYPE_INT64, vec![batch, positions]),
            ("attention_mask", DATA_TYPE_INT64, vec![batch, positions]),
            ("marker_pos", DATA_TYPE_INT64, vec![batch, options]),
            ("marker_mask", DATA_TYPE_BOOL, vec![batch, options]),
            ("qtype", DATA_TYPE_INT64, vec![batch]),
        ],
        outputs: vec![("logits", DATA_TYPE_FLOAT, vec![batch, options])],
    }
    .written(dir, "model.onnx")
}

impl Graph {
    fn written(self, dir: &Path, file: &str) -> PathBuf {
        let path = dir.join(file);
        self.write(&path);
        path
    }
}

/// Writes a `readout.json` sidecar into an artifact directory.
pub(super) fn write_readout(dir: &Path, readout: &serde_json::Value) -> PathBuf {
    let path = dir.join("readout.json");
    fs::write(
        &path,
        serde_json::to_vec_pretty(readout).expect("readout serializes"),
    )
    .expect("fixture directory is writable");
    path
}

/// Writes a lowercase `WordLevel` tokenizer that splits on whitespace only
/// and has no post-processor; special tokens are registered as added tokens.
pub(super) fn write_word_level_tokenizer(dir: &Path) -> PathBuf {
    write_tokenizer(
        dir,
        &["[PAD]", "[UNK]", "[CLS]", "[SEP]"],
        &["hello", "world", "tract", "embeds"],
        true,
    )
}

/// Writes a case-preserving `WordLevel` tokenizer that splits on whitespace
/// only: the five decision specials, then `words` in order.
/// Returns the path and every token's id.
pub(super) fn write_decision_tokenizer(
    dir: &Path,
    words: &[&str],
) -> (PathBuf, BTreeMap<String, u32>) {
    let vocab = DECISION_SPECIALS
        .iter()
        .chain(words)
        .enumerate()
        .map(|(id, token)| ((*token).to_owned(), u32::try_from(id).expect("ids fit u32")))
        .collect::<BTreeMap<_, _>>();
    let path = write_tokenizer(dir, &DECISION_SPECIALS, words, false);
    (path, vocab)
}

fn write_tokenizer(dir: &Path, specials: &[&str], words: &[&str], lowercase: bool) -> PathBuf {
    let vocab: serde_json::Map<String, serde_json::Value> = specials
        .iter()
        .chain(words)
        .enumerate()
        .map(|(id, token)| {
            (
                (*token).to_owned(),
                serde_json::Value::from(u64::try_from(id).expect("id")),
            )
        })
        .collect();
    let added_tokens: Vec<serde_json::Value> = specials
        .iter()
        .map(|content| {
            serde_json::json!({
                "id": vocab[*content], "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect();
    let normalizer = lowercase.then(|| {
        json!({
            "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
            "strip_accents": null, "lowercase": true,
        })
    });
    let json = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": normalizer,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": "\\s+"},
            "behavior": "Removed",
            "invert": false,
        },
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    });
    let path = dir.join("tokenizer.json");
    fs::write(
        &path,
        serde_json::to_vec(&json).expect("tokenizer serializes"),
    )
    .expect("fixture directory is writable");
    path
}

/// One `ValueInfoProto` with a tensor type of the given shape.
fn value_info(name: &str, elem_type: u64, dims: &[Dim]) -> Proto {
    let mut shape = Proto::default();
    for dim in dims {
        let mut dimension = Proto::default();
        match dim {
            Dim::Symbolic(name) => dimension.string(2, name),
            Dim::Fixed(value) => dimension.varint(1, u64::try_from(*value).expect("dim is set")),
        }
        shape.message(1, &dimension);
    }
    let mut tensor_type = Proto::default();
    tensor_type.varint(1, elem_type);
    tensor_type.message(2, &shape);
    let mut ty = Proto::default();
    ty.message(1, &tensor_type);
    let mut info = Proto::default();
    info.string(1, name);
    info.message(2, &ty);
    info
}

/// Minimal protobuf wire-format writer for length-delimited and varint fields.
#[derive(Default)]
struct Proto(Vec<u8>);

impl Proto {
    fn varint(&mut self, field: u64, value: u64) {
        self.tag(field, 0);
        push_varint(value, &mut self.0);
    }

    fn bytes(&mut self, field: u64, data: &[u8]) {
        self.tag(field, 2);
        push_varint(
            u64::try_from(data.len()).expect("fixture sizes fit u64"),
            &mut self.0,
        );
        self.0.extend_from_slice(data);
    }

    fn string(&mut self, field: u64, value: &str) {
        self.bytes(field, value.as_bytes());
    }

    fn message(&mut self, field: u64, message: &Proto) {
        self.bytes(field, &message.0);
    }

    fn tag(&mut self, field: u64, wire_type: u64) {
        push_varint(field << 3 | wire_type, &mut self.0);
    }
}

fn push_varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = u8::try_from(value & 0x7f).expect("seven bits fit u8");
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}
