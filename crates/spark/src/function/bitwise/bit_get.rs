// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, AsArray, Int8Array, Int32Array, PrimitiveArray,
    downcast_integer_array,
};
use arrow::compute::try_binary;
use arrow::datatypes::{ArrowNativeType, DataType, FieldRef, Int8Type, Int32Type};
use datafusion_common::utils::take_function_args;
use datafusion_common::{Result, internal_err, plan_err};
use datafusion_expr::{
    ColumnarValue, Documentation, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl,
    Signature, Volatility,
};
use datafusion_functions::utils::make_scalar_function;
use datafusion_macros::user_doc;

use crate::function::implicit_cast::{SparkInputType, SparkInputTypes};
use crate::function::nullability::{SparkNullability, spark_nullability};

/// Spark's `BitwiseGet` is a null-intolerant `BinaryExpression`.
const NULLABILITY: SparkNullability = SparkNullability::null_intolerant();

/// Spark-compatible `bit_get` expression.
///
/// <https://spark.apache.org/docs/latest/api/sql/index.html#bit_get>
#[user_doc(
    doc_section(label = "Math Functions"),
    description = "Returns the bit (0 or 1) at position `pos` of an integer, as a TINYINT. \
        Positions count from 0 at the least significant bit. \
        Returns NULL if either input is NULL. \
        Errors if `pos` is negative or not less than the bit width of the type of `expr`. \
        Integer literals are BIGINT in DataFusion but INT in Spark, so for an uncast literal the limit is 64 here and 32 in Spark. \
        DataFusion has no built-in `bit_get`.",
    syntax_example = "bit_get(expr, pos)",
    alternative_syntax = "getbit(expr, pos)",
    sql_example = r#"```sql
> SELECT bit_get(11, 0);
1
> SELECT bit_get(11, 2);
0
> SELECT bit_get(11, NULL);
NULL
```"#,
    argument(
        name = "expr",
        description = "Integer expression. Arrow UInt8, UInt16 and UInt32 inputs are read as SMALLINT, INT and BIGINT, the types Spark gives those Parquet columns, so the bit width is 16, 32 and 64. UInt64 is rejected, because Spark reads it as DECIMAL(20,0). NULL returns NULL."
    ),
    argument(
        name = "pos",
        description = "Integer bit position, from 0 to the bit width of `expr` minus 1. Any other value is an error. NULL returns NULL."
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct SparkBitGet {
    input_types: SparkInputTypes,
    aliases: Vec<String>,
}

impl Default for SparkBitGet {
    fn default() -> Self {
        Self::new()
    }
}

impl SparkBitGet {
    pub fn new() -> Self {
        Self {
            input_types: SparkInputTypes::check_only(
                vec![SparkInputType::Integral, SparkInputType::Integral],
                Volatility::Immutable,
            ),
            aliases: vec!["getbit".to_string()],
        }
    }
}

impl ScalarUDFImpl for SparkBitGet {
    fn name(&self) -> &str {
        "bit_get"
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn signature(&self) -> &Signature {
        self.input_types.signature()
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let types = self.input_types.coerce(self.name(), arg_types)?;
        // Spark has no unsigned types. Its Parquet reader gives UINT_8, UINT_16 and
        // UINT_32 columns the next wider signed type, and the bit width follows that type.
        let value = match &types[0] {
            DataType::UInt8 => DataType::Int16,
            DataType::UInt16 => DataType::Int32,
            DataType::UInt32 => DataType::Int64,
            DataType::UInt64 => {
                return plan_err!(
                    "[DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE] The first parameter of \
                     `{}` requires an integer type whose full range fits in BIGINT, \
                     however it has the type \"UInt64\". SQLSTATE: 42K09",
                    self.name()
                );
            }
            other => other.clone(),
        };
        Ok(vec![value, DataType::Int32])
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        internal_err!("return_field_from_args should be used instead")
    }

    fn return_field_from_args(&self, args: ReturnFieldArgs) -> Result<FieldRef> {
        Ok(NULLABILITY.return_field(self.name(), DataType::Int8, args.arg_fields))
    }

    spark_nullability!(NULLABILITY);

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        make_scalar_function(spark_bit_get, vec![])(&args.args)
    }
}

fn bit_at(
    bits: u64,
    pos: i32,
    bit_length: i32,
) -> std::result::Result<i8, arrow::error::ArrowError> {
    if pos < 0 || pos >= bit_length {
        return Err(arrow::error::ArrowError::ComputeError(format!(
            "bit_get: position {pos} is out of bounds. Expected pos < {bit_length} and pos >= 0"
        )));
    }
    Ok(((bits >> pos) & 1) as i8)
}

fn spark_bit_get_inner<T: ArrowPrimitiveType>(
    value: &PrimitiveArray<T>,
    pos: &Int32Array,
) -> Result<Int8Array> {
    let bit_length = (size_of::<T::Native>() * 8) as i32;

    let result: PrimitiveArray<Int8Type> = try_binary(value, pos, |value, pos| {
        // `coerce_types` widens unsigned inputs to signed types and rejects `UInt64`,
        // so every value that reaches this kernel fits in an i64.
        let bits = value.to_i64().ok_or_else(|| {
            arrow::error::ArrowError::ComputeError(
                "bit_get: value does not fit in an i64".to_string(),
            )
        })? as u64;
        bit_at(bits, pos, bit_length)
    })?;
    Ok(result)
}

fn spark_bit_get(args: &[ArrayRef]) -> Result<ArrayRef> {
    let [value, position] = take_function_args("bit_get", args)?;
    let pos_arg = position.as_primitive::<Int32Type>();
    let ret = downcast_integer_array!(
        value => spark_bit_get_inner(value, pos_arg),
        DataType::Null => Ok(Int8Array::new_null(value.len())),
        d => internal_err!("Unsupported datatype for bit_get: {d}"),
    )?;
    Ok(Arc::new(ret))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::datatypes::Field;

    #[test]
    fn test_bit_get_nullability_non_nullable_inputs() {
        let func = SparkBitGet::new();
        let value_field = Arc::new(Field::new("value", DataType::Int32, false));
        let pos_field = Arc::new(Field::new("pos", DataType::Int32, false));

        let out_field = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[value_field, pos_field],
                scalar_arguments: &[None, None],
            })
            .unwrap();

        assert_eq!(out_field.data_type(), &DataType::Int8);
        assert!(!out_field.is_nullable());
    }

    #[test]
    fn test_bit_get_nullability_nullable_inputs() {
        let func = SparkBitGet::new();
        let value_field = Arc::new(Field::new("value", DataType::Int32, true));
        let pos_field = Arc::new(Field::new("pos", DataType::Int32, false));

        let out_field = func
            .return_field_from_args(ReturnFieldArgs {
                arg_fields: &[value_field, pos_field],
                scalar_arguments: &[None, None],
            })
            .unwrap();

        assert_eq!(out_field.data_type(), &DataType::Int8);
        assert!(out_field.is_nullable());
    }

    #[test]
    fn test_bit_get_widens_unsigned_to_spark_types() {
        let func = SparkBitGet::new();
        for (input, widened) in [
            (DataType::UInt8, DataType::Int16),
            (DataType::UInt16, DataType::Int32),
            (DataType::UInt32, DataType::Int64),
            (DataType::Int8, DataType::Int8),
            (DataType::Int64, DataType::Int64),
        ] {
            assert_eq!(
                func.coerce_types(&[input, DataType::Int64]).unwrap(),
                vec![widened, DataType::Int32]
            );
        }
    }

    #[test]
    fn test_bit_get_rejects_uint64_and_non_integers() {
        let func = SparkBitGet::new();
        for args in [
            [DataType::UInt64, DataType::Int32],
            [DataType::Float64, DataType::Int32],
            [DataType::Int32, DataType::Utf8],
        ] {
            let err = func.coerce_types(&args).unwrap_err().to_string();
            assert!(
                err.contains("DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
                "{args:?}: {err}"
            );
        }
    }
}
