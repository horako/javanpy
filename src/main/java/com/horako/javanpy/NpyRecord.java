package com.horako.javanpy;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.util.Arrays;
import java.util.Objects;

/**
 * An immutable, independent snapshot of one structured record.
 * Field access never reads the source stream. Names are matched exactly, without
 * normalization. Snapshots remain usable after the reader advances, fails or closes.
 */
public final class NpyRecord {
    private final NpyStructuredDType dtype;
    private final long[] bits;
    private final byte[][] byteValues;
    private final String[] stringValues;
    private final NpyReadOptions options;

    NpyRecord(NpyStructuredDType dtype, long[] bits) {
        this(dtype, bits, null, null, NpyReadOptions.DEFAULT);
    }

    NpyRecord(NpyStructuredDType dtype, long[] bits, byte[][] byteValues,
              String[] stringValues, NpyReadOptions options) {
        this.dtype = Objects.requireNonNull(dtype, "dtype");
        if (bits.length != dtype.fields().size()) {
            throw new IllegalArgumentException("Record slot count must match the structured dtype");
        }
        this.bits = bits.clone();
        this.options = Objects.requireNonNull(options, "options");
        this.byteValues = byteValues == null ? null : byteValues.clone();
        if (this.byteValues != null) {
            for (int i = 0; i < this.byteValues.length; i++) {
                if (this.byteValues[i] != null) {
                    this.byteValues[i] = this.byteValues[i].clone();
                }
            }
        }
        this.stringValues = stringValues == null ? null : stringValues.clone();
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

    /**
     * Gets an S byte string as a defensive copy, without choosing a charset.
     * Trailing zero bytes are removed unless preserveStringPadding was enabled
     * when the reader was opened. Embedded zero bytes are retained.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not an S field
     */
    public byte[] getBytes(String fieldName) {
        int index = stringFieldIndex(fieldName, NpyDType.Kind.BYTE_STRING);
        byte[] bytes = byteValues[index];
        int length = NpyStringDecoder.byteStringLength(bytes, 0, bytes.length, options.preserveStringPadding());
        return Arrays.copyOf(bytes, length);
    }

    /**
     * Gets a U string validated during record reading. Trailing zero code-point
     * slots are always removed; embedded NUL values are retained.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the field is unknown or not a U field
     */
    public String getString(String fieldName) {
        int index = stringFieldIndex(fieldName, NpyDType.Kind.UNICODE);
        return stringValues[index];
    }

    /**
     * Strictly decodes an S field using an explicit charset and a fresh decoder,
     * after byte padding handling. This conversion performs no stream I/O and
     * cannot invalidate the reader. Lookup and dtype checks precede charset checks.
     *
     * @throws NullPointerException if fieldName or charset is null
     * @throws IllegalArgumentException if the field is unknown or not an S field
     * @throws java.nio.charset.CharacterCodingException if conversion fails
     * @throws IOException if the conservative decoded size exceeds 16 Mi UTF-16 code units
     */
    public String getString(String fieldName, Charset charset) throws IOException {
        int index = stringFieldIndex(fieldName, NpyDType.Kind.BYTE_STRING);
        Objects.requireNonNull(charset, "charset");
        byte[] bytes = byteValues[index];
        CharsetDecoder decoder = NpyStringDecoder.byteStringDecoder(charset,
                dtype.fields().get(index).dtype().itemWidthBytes());
        int length = NpyStringDecoder.byteStringLength(bytes, 0, bytes.length, options.preserveStringPadding());
        return NpyStringDecoder.decodeBytes(decoder, bytes, 0, length);
    }

    private int stringFieldIndex(String name, NpyDType.Kind kind) {
        int index = dtype.fieldIndex(name);
        if (dtype.fields().get(index).dtype().kind() != kind) {
            throw incompatible(name);
        }
        return index;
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
