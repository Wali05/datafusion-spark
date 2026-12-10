// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::sync::Arc;

use crate::config::chunk_base64_string;
use crate::function::nullability::{SparkNullability, spark_nullability};
use arrow::array::{
    Array, ArrayRef, AsArray, GenericBinaryBuilder, GenericStringArray, OffsetSizeTrait,
    StringViewArray,
};
use arrow::datatypes::DataType;
use datafusion_common::arrow::datatypes::{Field, FieldRef};
use datafusion_common::cast::{
    as_binary_view_array, as_fixed_size_binary_array, as_generic_binary_array,
};
use datafusion_common::types::{NativeType, logical_string};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, ScalarValue, exec_err, internal_err};
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{Coercion, Expr, ReturnFieldArgs, TypeSignatureClass, lit};
use datafusion_expr::{
    ColumnarValue, Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature,
    Volatility,
};
use datafusion_functions::expr_fn::encode;
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

/// The `encode` format that matches Spark's `base64`: standard alphabet, padded.
const BASE64_ENCODING: &str = "base64pad";

/// The line length of Java's MIME encoder, which Spark's `base64` uses when
/// `spark.sql.chunkBase64String.enabled` is on.
const MIME_LINE_LENGTH: usize = 76;

/// The separator Java's MIME encoder puts between lines.
const MIME_LINE_SEPARATOR: &str = "\r\n";

/// Spark-compatible `base64` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#base64>
#[user_doc(
    doc_section(label = "Binary String Functions"),
    description = "Encodes binary as a padded base64 string, using the standard alphabet. \
        Like Spark, the output is split into lines of 76 characters joined by `\\r\\n`, so an input of more \
        than 57 bytes gives more than one line. Set `spark.chunk_base64_string` to `false` for one line, \
        like Spark's `spark.sql.chunkBase64String.enabled`; the result is then the same as DataFusion's \
        `encode(expr, 'base64pad')`. DataFusion's `encode(expr, 'base64')` leaves out the padding. \
        String input is encoded as its UTF-8 bytes. Returns NULL if the input is NULL.",
    syntax_example = "base64(bin)",
    sql_example = r#"```sql
> SELECT base64('Spark SQL');
U3BhcmsgU1FM
> SELECT base64('Spark S');
U3BhcmsgUw==
```"#,
    argument(
        name = "bin",
        description = "Binary or string expression to encode. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkBase64 {
    signature: Signature,
}

impl Default for SparkBase64 {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkBase64 {
    pub fn new() -> Self {
        Self {
            signature: Signature::coercible(
                vec![Coercion::new_implicit(
                    TypeSignatureClass::Binary,
                    vec![TypeSignatureClass::Native(logical_string())],
                    NativeType::Binary,
                )],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkBase64 {
    fn name(&self) -> &str {
        "base64"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_type should not be called for {}", self.name())
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        let [bin] = take_function_args(self.name(), args.arg_fields)?;
        let return_type = match bin.data_type() {
            DataType::LargeBinary => DataType::LargeUtf8,
            _ => DataType::Utf8,
        };
        Ok(Arc::new(Field::new(
            self.name(),
            return_type,
            bin.is_nullable(),
        )))
    }

    fn invoke_with_args(&self, mut args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let chunk = chunk_base64_string(&args.config_options);
        // Without chunking, the same as the simplified form: encode(bin, 'base64pad')
        args.args
            .push(ColumnarValue::Scalar(ScalarValue::from(BASE64_ENCODING)));
        args.arg_fields
            .push(Arc::new(Field::new("encoding", DataType::Utf8, false)));
        let encoded = datafusion_functions::encoding::encode().invoke_with_args(args)?;
        if chunk {
            chunk_encoded(encoded)
        } else {
            Ok(encoded)
        }
    }

    fn simplify(
        &self,
        args: Vec<Expr>,
        info: &SimplifyContext,
    ) -> Result<ExprSimplifyResult> {
        // DataFusion's `encode` has no line splitting, so the rewrite only applies when
        // chunking is off.
        if chunk_base64_string(info.config_options()) {
            return Ok(ExprSimplifyResult::Original(args));
        }
        let [bin] = take_function_args(self.name(), args)?;
        Ok(ExprSimplifyResult::Simplified(encode(
            bin,
            lit(BASE64_ENCODING),
        )))
    }
}

/// Splits each base64 string into lines of [`MIME_LINE_LENGTH`] characters joined by
/// [`MIME_LINE_SEPARATOR`], as `java.util.Base64.getMimeEncoder()` does. There is no
/// separator after the last line.
fn chunk_encoded(encoded: ColumnarValue) -> Result<ColumnarValue> {
    match encoded {
        ColumnarValue::Scalar(scalar) => {
            let chunked = match scalar {
                ScalarValue::Utf8(value) => ScalarValue::Utf8(value.map(chunk_lines)),
                ScalarValue::LargeUtf8(value) => {
                    ScalarValue::LargeUtf8(value.map(chunk_lines))
                }
                ScalarValue::Utf8View(value) => {
                    ScalarValue::Utf8View(value.map(chunk_lines))
                }
                other => {
                    return internal_err!("base64 encoded to an unexpected {other:?}");
                }
            };
            Ok(ColumnarValue::Scalar(chunked))
        }
        ColumnarValue::Array(array) => {
            let chunked: ArrayRef = match array.data_type() {
                DataType::Utf8 => Arc::new(
                    array
                        .as_string::<i32>()
                        .iter()
                        .map(|value| value.map(chunk_lines))
                        .collect::<GenericStringArray<i32>>(),
                ),
                DataType::LargeUtf8 => Arc::new(
                    array
                        .as_string::<i64>()
                        .iter()
                        .map(|value| value.map(chunk_lines))
                        .collect::<GenericStringArray<i64>>(),
                ),
                DataType::Utf8View => Arc::new(
                    array
                        .as_string_view()
                        .iter()
                        .map(|value| value.map(chunk_lines))
                        .collect::<StringViewArray>(),
                ),
                other => return internal_err!("base64 encoded to an unexpected {other}"),
            };
            Ok(ColumnarValue::Array(chunked))
        }
    }
}

/// Splits one base64 string into lines. Base64 is ASCII, so every byte offset is a
/// character boundary.
fn chunk_lines(encoded: impl AsRef<str>) -> String {
    let encoded = encoded.as_ref();
    let lines = encoded.len().div_ceil(MIME_LINE_LENGTH);
    let mut out = String::with_capacity(
        encoded.len() + lines.saturating_sub(1) * MIME_LINE_SEPARATOR.len(),
    );
    let mut start = 0;
    while start < encoded.len() {
        if start > 0 {
            out.push_str(MIME_LINE_SEPARATOR);
        }
        let end = (start + MIME_LINE_LENGTH).min(encoded.len());
        out.push_str(&encoded[start..end]);
        start = end;
    }
    out
}

/// Spark's `UnBase64` is a null-intolerant `UnaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `unbase64` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#unbase64>
#[user_doc(
    doc_section(label = "Binary String Functions"),
    description = "Decodes a base64 string to binary, the same way as Java's MIME decoder, which Spark uses. \
        DataFusion has no built-in `unbase64`. Padding is optional, and characters outside the base64 \
        alphabet (such as spaces and line breaks) are skipped. A single leftover character at the end, \
        malformed padding, or base64 characters after the padding are errors. Returns NULL if the input is NULL.",
    syntax_example = "unbase64(str)",
    sql_example = r#"```sql
> SELECT arrow_cast(unbase64('U3BhcmsgU1FM'), 'Utf8');
Spark SQL
> SELECT arrow_cast(unbase64('YW Jj'), 'Utf8');
abc
> SELECT hex(unbase64('123'));
D76D
```"#,
    argument(
        name = "str",
        description = "String or binary expression holding base64 text. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkUnBase64 {
    signature: Signature,
}

impl Default for SparkUnBase64 {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkUnBase64 {
    pub fn new() -> Self {
        Self {
            signature: Signature::coercible(
                vec![Coercion::new_implicit(
                    TypeSignatureClass::Binary,
                    vec![TypeSignatureClass::Native(logical_string())],
                    NativeType::Binary,
                )],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for SparkUnBase64 {
    fn name(&self) -> &str {
        "unbase64"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_type should not be called for {}", self.name())
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs<'_>) -> Result<FieldRef> {
        let [str] = take_function_args(self.name(), args.arg_fields)?;
        let return_type = match str.data_type() {
            DataType::LargeBinary => DataType::LargeBinary,
            _ => DataType::Binary,
        };
        Ok(NULLABILITY.return_field(self.name(), return_type, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(spark_unbase64, vec![])(&args.args)
    }
}

fn spark_unbase64(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [array] = take_function_args("unbase64", args)?;
    match array.data_type() {
        DataType::Binary => {
            let array = as_generic_binary_array::<i32>(array)?;
            unbase64_array::<i32>(array.iter(), array.len())
        }
        DataType::LargeBinary => {
            let array = as_generic_binary_array::<i64>(array)?;
            unbase64_array::<i64>(array.iter(), array.len())
        }
        DataType::BinaryView => {
            let array = as_binary_view_array(array)?;
            unbase64_array::<i32>(array.iter(), array.len())
        }
        DataType::FixedSizeBinary(_) => {
            let array = as_fixed_size_binary_array(array)?;
            unbase64_array::<i32>(array.iter(), array.len())
        }
        other => exec_err!("unbase64 does not support type {other}"),
    }
}

fn unbase64_array<'a, O: OffsetSizeTrait>(
    iter: impl Iterator<Item = Option<&'a [u8]>>,
    len: usize,
) -> Result<ArrayRef> {
    let mut builder = GenericBinaryBuilder::<O>::with_capacity(len, 0);
    let mut buffer = Vec::new();
    for value in iter {
        match value {
            Some(bytes) => {
                buffer.clear();
                if let Err(msg) = decode_mime(bytes, &mut buffer) {
                    return exec_err!("Failed to decode value using base64: {msg}");
                }
                builder.append_value(&buffer);
            }
            None => builder.append_null(),
        }
    }
    Ok(Arc::new(builder.finish()))
}

const INVALID: u8 = 0xFF;
const PAD: u8 = 0xFE;

const DECODE_TABLE: [u8; 256] = {
    let alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut table = [INVALID; 256];
    let mut i = 0;
    while i < alphabet.len() {
        table[alphabet[i] as usize] = i as u8;
        i += 1;
    }
    table[b'=' as usize] = PAD;
    table
};

/// Decodes `input` the same way as `java.util.Base64.getMimeDecoder()`,
/// which Spark uses for `unbase64`.
///
/// Padding is optional and bytes outside the base64 alphabet are skipped.
/// A dangling single character, malformed padding, or base64 characters
/// after the padding are rejected.
fn decode_mime(input: &[u8], out: &mut Vec<u8>) -> Result<(), &'static str> {
    let mut bits: u32 = 0;
    let mut shift: i32 = 18;
    let mut pos = 0;
    while pos < input.len() {
        let value = DECODE_TABLE[input[pos] as usize];
        pos += 1;
        match value {
            INVALID => {}
            PAD => {
                // "=" after a complete unit is invalid and "xx=" needs a second "="
                let bad_ending = match shift {
                    18 => true,
                    6 => {
                        let next_is_pad = input.get(pos) == Some(&b'=');
                        pos += 1;
                        !next_is_pad
                    }
                    _ => false,
                };
                if bad_ending {
                    return Err("Input byte array has wrong 4-byte ending unit");
                }
                break;
            }
            _ => {
                bits |= (value as u32) << shift;
                shift -= 6;
                if shift < 0 {
                    out.extend_from_slice(&[
                        (bits >> 16) as u8,
                        (bits >> 8) as u8,
                        bits as u8,
                    ]);
                    bits = 0;
                    shift = 18;
                }
            }
        }
    }
    match shift {
        6 => out.push((bits >> 16) as u8),
        0 => out.extend_from_slice(&[(bits >> 16) as u8, (bits >> 8) as u8]),
        12 => return Err("Last unit does not have enough valid bits"),
        _ => {}
    }
    // after the padding only non-alphabet bytes (including "=") are allowed
    let rest = input.get(pos..).unwrap_or_default();
    if rest.iter().any(|b| DECODE_TABLE[*b as usize] < 64) {
        return Err("Input byte array has incorrect ending byte");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_lines_matches_java_mime_encoder() {
        assert_eq!(chunk_lines(""), "");
        let line = "A".repeat(MIME_LINE_LENGTH);
        assert_eq!(chunk_lines(&line), line);
        assert_eq!(chunk_lines(format!("{line}B")), format!("{line}\r\nB"));
        assert_eq!(
            chunk_lines(format!("{line}{line}")),
            format!("{line}\r\n{line}")
        );
        assert_eq!(
            chunk_lines(format!("{line}{line}CC")),
            format!("{line}\r\n{line}\r\nCC")
        );
    }

    #[test]
    fn test_chunk_encoded_keeps_nulls_and_types() -> Result<()> {
        let long = "A".repeat(MIME_LINE_LENGTH + 4);
        let chunked = format!("{}\r\nAAAA", "A".repeat(MIME_LINE_LENGTH));

        let array: ArrayRef = Arc::new(GenericStringArray::<i64>::from(vec![
            Some(long.as_str()),
            None,
            Some("YQ=="),
        ]));
        let ColumnarValue::Array(out) = chunk_encoded(ColumnarValue::Array(array))?
        else {
            panic!("expected an array");
        };
        let out = out.as_string::<i64>();
        assert_eq!(out.value(0), chunked);
        assert!(out.is_null(1));
        assert_eq!(out.value(2), "YQ==");

        let out = chunk_encoded(ColumnarValue::Scalar(ScalarValue::Utf8(Some(long))))?;
        let ColumnarValue::Scalar(ScalarValue::Utf8(Some(out))) = out else {
            panic!("expected a Utf8 scalar");
        };
        assert_eq!(out, chunked);
        Ok(())
    }

    fn decode(input: &str) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        decode_mime(input.as_bytes(), &mut out).map(|_| out)
    }

    #[test]
    fn test_decode_mime_matches_java_mime_decoder() {
        assert_eq!(decode("U3BhcmsgU1FM").unwrap(), b"Spark SQL");
        assert_eq!(decode("U3BhcmsgU1E=").unwrap(), b"Spark SQ");
        assert_eq!(decode("U3BhcmsgUw==").unwrap(), b"Spark S");
        assert_eq!(decode("U3BhcmsgUw").unwrap(), b"Spark S");
        assert_eq!(decode("123").unwrap(), [0xD7, 0x6D]);
        assert_eq!(decode("12").unwrap(), [0xD7]);
        assert_eq!(decode("YW Jj").unwrap(), b"abc");
        assert_eq!(decode("YWJj\r\nZGVm").unwrap(), b"abcdef");
        assert_eq!(decode("YWJj!!").unwrap(), b"abc");
        assert_eq!(decode("YQ==\r\n").unwrap(), b"a");
        assert_eq!(decode("YQ===").unwrap(), b"a");
        assert_eq!(decode("Y\u{e9}Q").unwrap(), b"a");
        assert_eq!(decode("!!!!").unwrap(), b"");
        assert_eq!(decode("").unwrap(), b"");

        assert_eq!(
            decode("Y").unwrap_err(),
            "Last unit does not have enough valid bits"
        );
        assert_eq!(
            decode("YWJjZ").unwrap_err(),
            "Last unit does not have enough valid bits"
        );
        assert_eq!(
            decode("Y=").unwrap_err(),
            "Last unit does not have enough valid bits"
        );
        for input in ["=", "YWJj=", "YQ=", "YQ=!"] {
            assert_eq!(
                decode(input).unwrap_err(),
                "Input byte array has wrong 4-byte ending unit",
                "{input}"
            );
        }
        assert_eq!(
            decode("YQ==YQ==").unwrap_err(),
            "Input byte array has incorrect ending byte"
        );
    }
}
