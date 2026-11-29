package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.util.Arrays;
import java.util.NoSuchElementException;
import java.util.Objects;

/**
 * Decodes scalar elements in physical payload order.
 * The supplied stream remains owned by the caller.
 */
final class NpyValueDecoder {
    private final InputStream input;
    private final NpyDType dtype;
    private final long width;
    private final NpyReadOptions options;
    private final boolean littleEndian;
    private final byte[] scratch = new byte[8];
    private long remaining;
    private IOException failure;

    NpyValueDecoder(InputStream input, NpyDType dtype, long elementCount) {
        this(input, dtype, elementCount, NpyReadOptions.DEFAULT);
    }

    NpyValueDecoder(InputStream input, NpyDType dtype, long elementCount, NpyReadOptions options) {
        this.input = Objects.requireNonNull(input, "input");
        this.dtype = Objects.requireNonNull(dtype, "dtype");
        this.options = Objects.requireNonNull(options, "options");
        if (elementCount < 0) {
            throw new IllegalArgumentException("Element count must be nonnegative");
        }
        NpyStringDecoder.validateWidth(dtype, elementCount);
        if (dtype.itemWidthBytes() != 0 && elementCount > Long.MAX_VALUE / dtype.itemWidthBytes()) {
            throw new IllegalArgumentException("NPY payload size exceeds the supported long range");
        }
        this.width = dtype.itemWidthBytes();
        this.littleEndian = NpyNumericDecoder.isLittleEndian(dtype.byteOrder());
        this.remaining = elementCount;
    }

    boolean hasNext() {
        ensureUsable();
        return remaining > 0;
    }

    IOException failure() {
        return failure;
    }

    long readLong() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.SIGNED_INTEGER
                || (dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER && width < Long.BYTES));
        long bits = readBits();
        long value = dtype.kind() == NpyDType.Kind.SIGNED_INTEGER
                ? NpyNumericDecoder.signedLong(bits, (int) width)
                : NpyNumericDecoder.unsignedLong(bits, (int) width);
        remaining--;
        return value;
    }

    BigInteger readUnsignedLong() throws IOException {
        return NpyNumericDecoder.unsignedLongToBigInteger(readUnsignedLongBits());
    }

    long readUnsignedLongBits() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER && width == Long.BYTES);
        long bits = readBits();
        remaining--;
        return bits;
    }

    float readFloat() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.FLOAT && width == Float.BYTES);
        float value = NpyNumericDecoder.floatFromBits(readBits());
        remaining--;
        return value;
    }

    double readDouble() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.FLOAT && width == Double.BYTES);
        double value = NpyNumericDecoder.doubleFromBits(readBits());
        remaining--;
        return value;
    }

    boolean readBoolean() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.BOOLEAN);
        boolean value = readBits() != 0;
        remaining--;
        return value;
    }

    byte[] readBytes() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.BYTE_STRING);
        try {
            byte[] bytes = readByteString();
            int length = NpyStringDecoder.byteStringLength(bytes, 0, bytes.length, options.preserveStringPadding());
            byte[] value = length == bytes.length ? bytes : Arrays.copyOf(bytes, length);
            remaining--;
            return value;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    /** Fills private eager storage without allocating an intermediate element. */
    void readBytesInto(byte[] destination, int offset) throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.BYTE_STRING);
        Objects.checkFromIndexSize(offset, Math.toIntExact(width), destination.length);
        try {
            NpyStringDecoder.readBytesInto(input, destination, offset, (int) width, width, 0);
            remaining--;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    String readString(Charset charset) throws IOException {
        ensureCompatible(dtype.kind() == NpyDType.Kind.BYTE_STRING);
        Objects.requireNonNull(charset, "charset");
        ensureRemaining();
        try {
            CharsetDecoder charsetDecoder = NpyStringDecoder.byteStringDecoder(charset, width);
            byte[] bytes = readByteString();
            int length = NpyStringDecoder.byteStringLength(bytes, 0, bytes.length, options.preserveStringPadding());
            String value = NpyStringDecoder.decodeBytes(charsetDecoder, bytes, 0, length);
            remaining--;
            return value;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    String readString() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.UNICODE);
        try {
            String result = NpyStringDecoder.readUnicode(input, dtype, width, 0);
            remaining--;
            return result;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    private byte[] readByteString() throws IOException {
        byte[] bytes = new byte[Math.toIntExact(width)];
        NpyStringDecoder.readBytesInto(input, bytes, 0, bytes.length, width, 0);
        return bytes;
    }

    private void ensureReadable(boolean compatible) {
        ensureCompatible(compatible);
        ensureRemaining();
    }

    private void ensureCompatible(boolean compatible) {
        ensureUsable();
        if (!compatible) {
            throw new IllegalArgumentException("Incompatible read for dtype " + dtype.descriptor());
        }
    }

    private void ensureRemaining() {
        if (remaining == 0) {
            throw new NoSuchElementException("NPY payload is exhausted");
        }
    }

    private void ensureUsable() {
        if (failure != null) {
            throw new IllegalStateException("NPY decoder cannot be used after a read failure", failure);
        }
    }

    private long readBits() throws IOException {
        try {
            return NpyNumericDecoder.readBits(input, scratch, (int) width, littleEndian);
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }
}
