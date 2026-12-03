//! Hand-encoded ONNX and tokenizer fixtures; no protobuf dependency.

use std::{
    fmt, fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// Batch or sequence axis of the lookup encoder fixture.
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
/// `AttributeProto.AttributeType.INT`.
const ATTRIBUTE_TYPE_INT: u64 = 2;
const IR_VERSION: u64 = 8;
const OPSET_VERSION: u64 = 13;

/// Writes an encoder whose graph is `Gather(table, input_ids, axis=0)`, so
/// `last_hidden_state[row, position] == table[input_ids[row, position]]`.
pub(super) fn write_lookup_encoder(
    dir: &Path,
    table: &[[f32; 4]],
    batch: Dim,
    sequence: Dim,
) -> PathBuf {
    let vocab = i64::try_from(table.len()).expect("fixture vocab fits i64");
    let mut raw = Vec::with_capacity(table.len() * 16);
    for row in table {
        for value in row {
            raw.extend_from_slice(&value.to_le_bytes());
        }
    }
    let mut gather = Proto::default();
    gather.string(1, "table");
    gather.string(1, "input_ids");
    gather.string(2, "last_hidden_state");
    gather.string(3, "gather");
    gather.string(4, "Gather");
    let mut axis = Proto::default();
    axis.string(1, "axis");
    axis.varint(20, ATTRIBUTE_TYPE_INT);
    axis.varint(3, 0);
    gather.message(5, &axis);
    let mut weights = Proto::default();
    weights.varint(1, u64::try_from(vocab).expect("vocab is positive"));
    weights.varint(1, 4);
    weights.varint(2, DATA_TYPE_FLOAT);
    weights.string(8, "table");
    weights.bytes(9, &raw);
    let mut graph = Proto::default();
    graph.string(2, "lookup_encoder");
    graph.message(1, &gather);
    graph.message(5, &weights);
    graph.message(
        11,
        &value_info("input_ids", DATA_TYPE_INT64, [batch, sequence]),
    );
    graph.message(
        12,
        &value_info(
            "last_hidden_state",
            DATA_TYPE_FLOAT,
            [batch, sequence, Dim::Fixed(4)],
        ),
    );
    let mut opset = Proto::default();
    opset.string(1, "");
    opset.varint(2, OPSET_VERSION);
    let mut model = Proto::default();
    model.varint(1, IR_VERSION);
    model.string(2, "animist-fixture");
    model.message(7, &graph);
    model.message(8, &opset);
    let path = dir.join("lookup-encoder.onnx");
    fs::write(&path, model.0).expect("fixture directory is writable");
    path
}

/// Writes a lowercase `WordLevel` tokenizer with whitespace pre-tokenization
/// and no post-processor; special tokens are registered as added tokens.
pub(super) fn write_word_level_tokenizer(dir: &Path) -> PathBuf {
    let vocab = {
        let mut vocab = serde_json::Map::new();
        for (id, token) in [
            "[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world", "tract", "embeds",
        ]
        .into_iter()
        .enumerate()
        {
            vocab.insert(
                token.to_owned(),
                serde_json::Value::from(u64::try_from(id).expect("id")),
            );
        }
        vocab
    };
    let added_tokens: Vec<serde_json::Value> = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
        .into_iter()
        .map(|content| {
            serde_json::json!({
                "id": vocab[content], "content": content, "single_word": false,
                "lstrip": false, "rstrip": false, "normalized": false, "special": true,
            })
        })
        .collect();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": {
            "type": "BertNormalizer", "clean_text": true, "handle_chinese_chars": true,
            "strip_accents": null, "lowercase": true,
        },
        "pre_tokenizer": {"type": "Whitespace"},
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
fn value_info<const N: usize>(name: &str, elem_type: u64, dims: [Dim; N]) -> Proto {
    let mut shape = Proto::default();
    for dim in dims {
        let mut dimension = Proto::default();
        match dim {
            Dim::Symbolic(name) => dimension.string(2, name),
            Dim::Fixed(value) => dimension.varint(1, u64::try_from(value).expect("dim is set")),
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
