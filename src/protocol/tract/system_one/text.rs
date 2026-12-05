//! JSON and Python-literal text of state, instructions, and criteria, in the
//! exact form the reference prompt builders write them.

use std::fmt::Write as _;

use serde_json::Value;

/// `json.dumps(value, ensure_ascii=False)`: default separators, non-ASCII kept.
pub(super) fn json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

/// Python `str(value)`: single-quoted literals and `True`, `False`, `None`.
pub(super) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(boolean) => (if *boolean { "True" } else { "False" }).into(),
        Value::Number(number) => py_number(number),
        Value::String(string) => py_string(string),
        Value::Array(items) => {
            let items = items.iter().map(py_repr).collect::<Vec<_>>();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let members = map
                .iter()
                .map(|(key, value)| format!("{}: {}", py_string(key), py_repr(value)))
                .collect::<Vec<_>>();
            format!("{{{}}}", members.join(", "))
        }
    }
}

/// Python truthiness: null, false, zero, and empty containers are false.
pub(super) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(boolean) => *boolean,
        Value::Number(number) => number.as_f64().is_some_and(|number| number != 0.0),
        Value::String(string) => !string.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(boolean) => out.push_str(if *boolean { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(string) => push_json_string(string, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                push_json_string(key, out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

/// Escapes exactly what `json.dumps` escapes: quotes, backslashes, and
/// control characters below U+0020.
fn push_json_string(string: &str, out: &mut String) {
    out.push('"');
    for character in string.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            control if u32::from(control) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(control));
            }
            other => out.push(other),
        }
    }
    out.push('"');
}

/// `repr(float)`: shortest round-trip digits, fixed-point for magnitudes in
/// `[1e-4, 1e16)` and `d.ddde±XX` outside it.
fn py_number(number: &serde_json::Number) -> String {
    if !number.is_f64() {
        return number.to_string();
    }
    let float = number.as_f64().unwrap_or(f64::NAN);
    let scientific = format!("{float:e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .map_or(("", "0"), |(mantissa, exponent)| (mantissa, exponent));
    let exponent = exponent.parse::<i32>().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let fixed = format!("{float}");
        return if fixed.contains('.') {
            fixed
        } else {
            format!("{fixed}.0")
        };
    }
    format!("{mantissa}e{exponent:+03}")
}

/// `repr(str)`: single quotes unless the text holds a single quote and no
/// double quote; control characters are escaped.
fn py_string(string: &str) -> String {
    let quote = if string.contains('\'') && !string.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(string.len() + 2);
    out.push(quote);
    for character in string.chars() {
        match character {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if u32::from(control) < 0x20 || u32::from(control) == 0x7f => {
                let _ = write!(out, "\\x{:02x}", u32::from(control));
            }
            other => {
                if other == quote {
                    out.push('\\');
                }
                out.push(other);
            }
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{json_dumps, py_repr, truthy};

    #[test]
    fn json_dumps_uses_python_separators_and_keeps_non_ascii() {
        let value = json!({"b": [1, 1.5, null, true], "a": "é \"q\"\n"});
        assert_eq!(
            json_dumps(&value),
            "{\"a\": \"é \\\"q\\\"\\n\", \"b\": [1, 1.5, null, true]}"
        );
        assert_eq!(json_dumps(&json!([])), "[]");
        assert_eq!(json_dumps(&json!("x")), "\"x\"");
    }

    #[test]
    fn py_repr_writes_python_literals() {
        assert_eq!(
            py_repr(&json!({"k": [1, 1.0, true, null], "it's": "a"})),
            "{\"it's\": 'a', 'k': [1, 1.0, True, None]}"
        );
        assert_eq!(py_repr(&json!("it's")), "\"it's\"");
        assert_eq!(py_repr(&json!(0.00001)), "1e-05");
        assert_eq!(py_repr(&json!(1e16)), "1e+16");
        assert_eq!(py_repr(&json!(-0.0)), "-0.0");
        assert_eq!(py_repr(&json!("tab\tx")), "'tab\\tx'");
    }

    #[test]
    fn truthy_follows_python() {
        for false_value in [
            json!(null),
            json!(false),
            json!(0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            assert!(!truthy(&false_value), "{false_value}");
        }
        for true_value in [
            json!(true),
            json!(0.5),
            json!("x"),
            json!([0]),
            json!({"a": 0}),
        ] {
            assert!(truthy(&true_value), "{true_value}");
        }
    }
}
