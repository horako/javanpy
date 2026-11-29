package com.horako.javanpy;

import java.math.BigInteger;
import java.util.Objects;

/**
 * An immutable, independent snapshot of one structured record.
 * Field access never reads the source stream. Names are matched exactly, without
 * normalization. Snapshots remain usable after the reader advances, fails or closes.
 */
public final class NpyRecord {
    private final NpyStructuredDType dtype;
    private final long[] bits;

    NpyRecord(NpyStructuredDType dtype, long[] bits) {
        this.dtype = Objects.requireNonNull(dtype, "dtype");
        if (bits.length != dtype.fields().size()) {
            throw new IllegalArgumentException("Record slot count must match the structured dtype");
        }
        this.bits = bits.clone();
    }

    /** Returns the immutable structured dtype of this record. */
    public NpyStructuredDType dtype() {
        return dtype;
    }

    /**
     * Gets a signed integer or an unsigned integer of at most 32 bits.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or incompatible
     */
    public long getLong(String fieldName) {
        int index = dtype.fieldIndex(fieldName);
        NpyDType type = dtype.fields().get(index).dtype();
        int width = (int) type.itemWidthBytes();
        if (type.kind() == NpyDType.Kind.SIGNED_INTEGER) {
            return NpyNumericDecoder.signedLong(bits[index], width);
        }
        if (type.kind() == NpyDType.Kind.UNSIGNED_INTEGER && width < Long.BYTES) {
            return NpyNumericDecoder.unsignedLong(bits[index], width);
        }
        throw incompatible(fieldName);
    }

    /**
     * Gets a uint64 exactly, allocating a BigInteger only for this access.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not uint64
     */
    public BigInteger getUnsignedLong(String fieldName) {
        return NpyNumericDecoder.unsignedLongToBigInteger(getUnsignedLongBits(fieldName));
    }

    /**
     * Gets the raw bits of a uint64 as a signed Java long.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not uint64
     */
    public long getUnsignedLongBits(String fieldName) {
        return fieldBits(fieldName, NpyDType.Kind.UNSIGNED_INTEGER, Long.BYTES);
    }

    /**
     * Gets a float32 without numeric conversion.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not float32
     */
    public float getFloat(String fieldName) {
        return NpyNumericDecoder.floatFromBits(fieldBits(fieldName, NpyDType.Kind.FLOAT, Float.BYTES));
    }

    /**
     * Gets a float64 without numeric conversion.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not float64
     */
    public double getDouble(String fieldName) {
        return NpyNumericDecoder.doubleFromBits(fieldBits(fieldName, NpyDType.Kind.FLOAT, Double.BYTES));
    }

    private long fieldBits(String name, NpyDType.Kind kind, int width) {
        int index = dtype.fieldIndex(name);
        NpyDType type = dtype.fields().get(index).dtype();
        if (type.kind() != kind || type.itemWidthBytes() != width) {
            throw incompatible(name);
        }
        return bits[index];
    }

    private IllegalArgumentException incompatible(String name) {
        return new IllegalArgumentException("Incompatible read for structured field: " + name);
    }
}
