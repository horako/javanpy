package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.util.Arrays;
import java.util.NoSuchElementException;
import java.util.Objects;

/**
 * Decodes scalar elements in physical payload order.
 * The supplied stream remains owned by the caller.
 */
final class NpyValueDecoder {
    static final int MAX_STRING_BYTES = 16 * 1024 * 1024;
    static final int MAX_STRING_CHARS = 16 * 1024 * 1024;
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
        if (elementCount > 0
                && (dtype.kind() == NpyDType.Kind.BYTE_STRING || dtype.kind() == NpyDType.Kind.UNICODE)
                && dtype.itemWidthBytes() > MAX_STRING_BYTES) {
            throw new IllegalArgumentException("String item width exceeds the supported "
                    + MAX_STRING_BYTES + " byte limit: " + dtype.descriptor());
        }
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
            int length = byteStringLength(bytes);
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
            readFully(destination, offset, (int) width, 0);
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
            CharsetDecoder charsetDecoder = byteStringDecoder(charset, width);
            byte[] bytes = readByteString();
            String value = charsetDecoder.decode(ByteBuffer.wrap(bytes, 0, byteStringLength(bytes))).toString();
            remaining--;
            return value;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    static CharsetDecoder byteStringDecoder(Charset charset, long width) throws IOException {
        CharsetDecoder decoder = charset.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        checkedStringLength(Math.ceil(width * (double) decoder.maxCharsPerByte()));
        return decoder;
    }

    String readString() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.UNICODE);
        try {
            checkedStringLength(width / Integer.BYTES * 2);
            byte[] buffer = new byte[(int) Math.min(width, 8192)];
            StringBuilder value = new StringBuilder((int) Math.min(width / Integer.BYTES, 8192));
            int unpaddedLength = 0;
            for (long offset = 0; offset < width; offset += buffer.length) {
                int length = (int) Math.min(buffer.length, width - offset);
                readFully(buffer, length, offset);
                for (int i = 0; i < length; i += Integer.BYTES) {
                    long codePoint = NpyNumericDecoder.bits(buffer, i, Integer.BYTES, littleEndian);
                    if (codePoint > Character.MAX_CODE_POINT
                            || (codePoint >= Character.MIN_SURROGATE && codePoint <= Character.MAX_SURROGATE)) {
                        throw new IOException("Invalid Unicode scalar 0x" + Long.toHexString(codePoint)
                                + " at slot " + ((offset + i) / Integer.BYTES)
                                + " for dtype " + dtype.descriptor());
                    }
                    value.appendCodePoint((int) codePoint);
                    if (codePoint != 0) {
                        unpaddedLength = value.length();
                    }
                }
            }
            value.setLength(unpaddedLength);
            String result = value.toString();
            remaining--;
            return result;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    static int checkedStringLength(double length) throws IOException {
        if (!Double.isFinite(length) || length < 0 || length > MAX_STRING_CHARS) {
            throw new IOException("Decoded string exceeds the supported "
                    + MAX_STRING_CHARS + " UTF-16 code-unit limit");
        }
        return (int) length;
    }

    private byte[] readByteString() throws IOException {
        byte[] bytes = new byte[Math.toIntExact(width)];
        readFully(bytes, bytes.length, 0);
        return bytes;
    }

    private int byteStringLength(byte[] bytes) {
        int length = bytes.length;
        if (!options.preserveStringPadding()) {
            while (length > 0 && bytes[length - 1] == 0) {
                length--;
            }
        }
        return length;
    }

    private void readFully(byte[] bytes, int length, long offset) throws IOException {
        readFully(bytes, 0, length, offset);
    }

    private void readFully(byte[] bytes, int destinationOffset, int length, long offset) throws IOException {
        NpyNumericDecoder.readFully(input, bytes, destinationOffset, length, width, offset);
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
