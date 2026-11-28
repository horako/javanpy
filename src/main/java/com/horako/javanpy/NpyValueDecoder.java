package com.horako.javanpy;

import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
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
        this.littleEndian = switch (dtype.byteOrder()) {
            case LITTLE_ENDIAN -> true;
            case BIG_ENDIAN, NOT_APPLICABLE -> false;
            case NATIVE -> ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN;
        };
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
                ? (bits << (Long.SIZE - width * Byte.SIZE)) >> (Long.SIZE - width * Byte.SIZE)
                : bits;
        remaining--;
        return value;
    }

    BigInteger readUnsignedLong() throws IOException {
        long bits = readUnsignedLongBits();
        BigInteger value = BigInteger.valueOf(bits & Long.MAX_VALUE);
        return bits < 0 ? value.setBit(Long.SIZE - 1) : value;
    }

    long readUnsignedLongBits() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER && width == Long.BYTES);
        long bits = readBits();
        remaining--;
        return bits;
    }

    float readFloat() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.FLOAT && width == Float.BYTES);
        float value = Float.intBitsToFloat((int) readBits());
        remaining--;
        return value;
    }

    double readDouble() throws IOException {
        ensureReadable(dtype.kind() == NpyDType.Kind.FLOAT && width == Double.BYTES);
        double value = Double.longBitsToDouble(readBits());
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
                    long codePoint = 0;
                    for (int j = 0; j < Integer.BYTES; j++) {
                        int index = littleEndian ? i + Integer.BYTES - 1 - j : i + j;
                        codePoint = (codePoint << Byte.SIZE) | Byte.toUnsignedInt(buffer[index]);
                    }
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
        // InputStream's default bulk read can suppress I/O failures after partial progress.
        for (int received = 0; received < length; received++) {
            int next = input.read();
            if (next < 0) {
                throw new EOFException("Truncated NPY payload: expected " + width
                        + " bytes for an element, received " + (offset + received));
            }
            bytes[destinationOffset + received] = (byte) next;
        }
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
            for (int i = 0; i < width; i++) {
                int next = input.read();
                if (next < 0) {
                    throw new EOFException("Truncated NPY payload: expected " + width
                            + " bytes for an element, received " + i);
                }
                scratch[i] = (byte) next;
            }
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }

        long bits = 0;
        for (int i = 0; i < width; i++) {
            int index = littleEndian ? Math.toIntExact(width) - 1 - i : i;
            bits = (bits << Byte.SIZE) | Byte.toUnsignedLong(scratch[index]);
        }
        return bits;
    }
}
