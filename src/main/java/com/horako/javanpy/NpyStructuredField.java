package com.horako.javanpy;

import java.util.Objects;

/**
 * A named numeric or fixed-width string scalar field in a structured NPY record.
 *
 * <p>Construction rejects null names or dtypes with {@link NullPointerException},
 * and empty names, unsupported dtypes or invalid byte ranges with
 * {@link IllegalArgumentException}. Padding is not represented as a named field.</p>
 *
 * @param name the nonempty, case-sensitive field name
 * @param dtype the validated scalar numeric, {@code S} or {@code U} dtype
 * @param offsetBytes the nonnegative byte offset within a record
 */
public record NpyStructuredField(String name, NpyDType dtype, long offsetBytes) {
    public NpyStructuredField {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(dtype, "dtype");
        if (name.isEmpty()) {
            throw new IllegalArgumentException("Structured field names must be nonempty");
        }
        if (dtype.kind() != NpyDType.Kind.SIGNED_INTEGER
                && dtype.kind() != NpyDType.Kind.UNSIGNED_INTEGER
                && dtype.kind() != NpyDType.Kind.FLOAT
                && dtype.kind() != NpyDType.Kind.BYTE_STRING
                && dtype.kind() != NpyDType.Kind.UNICODE) {
            throw new IllegalArgumentException("Structured fields must have scalar numeric, S or U dtypes");
        }
        if (offsetBytes < 0 || offsetBytes > Long.MAX_VALUE - dtype.itemWidthBytes()) {
            throw new IllegalArgumentException("Structured field byte range exceeds the supported long range");
        }
    }
}
