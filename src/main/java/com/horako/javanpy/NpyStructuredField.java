package com.horako.javanpy;

import java.util.List;
import java.util.Objects;

/**
 * A named scalar or fixed-size subarray field in a structured NPY record.
 *
 * <p>Construction rejects null arguments or dimensions with {@link NullPointerException},
 * and empty names, unsupported dtypes, negative dimensions or invalid byte ranges with
 * {@link IllegalArgumentException}. Padding is not represented as a named field.</p>
 *
 * <p>The three-argument scalar constructor and original accessors remain available.
 * The fourth record component changes record-pattern arity, reflective component
 * lists and the generated {@code toString()} and hash values. Equality includes
 * the subarray shape.</p>
 *
 * @param name the nonempty, case-sensitive field name
 * @param dtype the validated base scalar numeric, {@code S} or {@code U} dtype
 * @param offsetBytes the nonnegative byte offset within a record
 * @param subarrayShape the immutable field dimensions, empty for a scalar (not the parent shape)
 */
public record NpyStructuredField(String name, NpyDType dtype, long offsetBytes, List<Long> subarrayShape) {
    /** Creates a scalar field with no subarray dimensions. */
    public NpyStructuredField(String name, NpyDType dtype, long offsetBytes) {
        this(name, dtype, offsetBytes, List.of());
    }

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
        subarrayShape = List.copyOf(subarrayShape);
        for (long dimension : subarrayShape) {
            if (dimension < 0) {
                throw new IllegalArgumentException("Structured subarray dimensions must be nonnegative");
            }
        }
        long width = checkedItemWidth(dtype, subarrayShape);
        if (offsetBytes < 0 || offsetBytes > Long.MAX_VALUE - width) {
            throw new IllegalArgumentException("Structured field byte range exceeds the supported long range");
        }
    }

    /** Returns whether the field has its own dimensions, even if it occupies no bytes. */
    public boolean isSubarray() {
        return !subarrayShape.isEmpty();
    }

    /** Returns the complete serialized field width within one record, excluding padding. */
    public long itemWidthBytes() {
        return checkedItemWidth(dtype, subarrayShape);
    }

    long elementCount() {
        return checkedElementCount(subarrayShape);
    }

    private static long checkedItemWidth(NpyDType dtype, List<Long> shape) {
        long count = checkedElementCount(shape);
        try {
            return Math.multiplyExact(count, dtype.itemWidthBytes());
        } catch (ArithmeticException exception) {
            throw new IllegalArgumentException("Structured field width exceeds the supported long range", exception);
        }
    }

    private static long checkedElementCount(List<Long> shape) {
        if (shape.contains(0L)) {
            return 0;
        }
        long count = 1;
        try {
            for (long dimension : shape) {
                count = Math.multiplyExact(count, dimension);
            }
        } catch (ArithmeticException exception) {
            throw new IllegalArgumentException("Structured subarray element count exceeds the supported long range",
                    exception);
        }
        return count;
    }
}
