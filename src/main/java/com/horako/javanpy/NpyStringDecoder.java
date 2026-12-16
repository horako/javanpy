package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CodingErrorAction;
import java.util.Objects;

/**
 * Stateless fixed-width string operations. Callers own streams, storage,
 * element counts, dtype compatibility checks and permanent failure state.
 */
final class NpyStringDecoder {
    static final int MAX_STRING_BYTES = 16 * 1024 * 1024;
    static final int MAX_STRING_CHARS = 16 * 1024 * 1024;
    static final int EAGER_ARRAY_BYTES = 64;
    static final int EAGER_UNICODE_VALUE_BYTES = Long.BYTES + 96;

    private NpyStringDecoder() {
    }

    static long unicodeWorkspaceBytes(long width) {
        return Math.addExact(Math.multiplyExact(4L, width), 16 * 1024 + 256);
    }

    static void validateWidth(NpyDType dtype, long count) {
        if (count > 0
                && (dtype.kind() == NpyDType.Kind.BYTE_STRING || dtype.kind() == NpyDType.Kind.UNICODE)
                && dtype.itemWidthBytes() > MAX_STRING_BYTES) {
            throw new IllegalArgumentException("String item width exceeds the supported "
                    + MAX_STRING_BYTES + " byte limit: " + dtype.descriptor());
        }
    }

    static void readBytesInto(InputStream input, byte[] destination, int offset, int width,
                              long elementWidth, long elementOffset) throws IOException {
        NpyNumericDecoder.readFully(input, destination, offset, width, elementWidth, elementOffset);
    }

    static int byteStringLength(byte[] bytes, int offset, int width, boolean preservePadding) {
        Objects.checkFromIndexSize(offset, width, bytes.length);
        int length = width;
        if (!preservePadding) {
            while (length > 0 && bytes[offset + length - 1] == 0) {
                length--;
            }
        }
        return length;
    }

    static CharsetDecoder byteStringDecoder(Charset charset, long width) throws IOException {
        CharsetDecoder decoder = charset.newDecoder()
                .onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT);
        checkedStringLength(Math.ceil(width * (double) decoder.maxCharsPerByte()));
        return decoder;
    }

    static String decodeBytes(CharsetDecoder decoder, byte[] bytes, int offset, int length) throws IOException {
        ByteBuffer element = ByteBuffer.wrap(bytes, offset, length).slice().asReadOnlyBuffer();
        return decoder.decode(element).toString();
    }

    static String readUnicode(InputStream input, NpyDType dtype,
                              long elementWidth, long elementOffset) throws IOException {
        return readUnicode(input, dtype, elementWidth, elementOffset, null);
    }

    static String readUnicode(InputStream input, NpyDType dtype, long elementWidth,
                              long elementOffset, byte[] workspace) throws IOException {
        long width = dtype.itemWidthBytes();
        checkedStringLength(width / Integer.BYTES * 2);
        if (width == 0) {
            return "";
        }
        boolean littleEndian = NpyNumericDecoder.isLittleEndian(dtype.byteOrder());
        byte[] buffer = workspace != null ? workspace : new byte[(int) Math.min(width, 8192)];
        StringBuilder value = new StringBuilder((int) Math.min(width / Integer.BYTES, 8192));
        int unpaddedLength = 0;
        for (long offset = 0; offset < width; offset += buffer.length) {
            int length = (int) Math.min(buffer.length, width - offset);
            NpyNumericDecoder.readFully(input, buffer, 0, length, elementWidth, elementOffset + offset);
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
        return value.toString();
    }

    static int checkedStringLength(double length) throws IOException {
        if (!Double.isFinite(length) || length < 0 || length > MAX_STRING_CHARS) {
            throw new IOException("Decoded string exceeds the supported "
                    + MAX_STRING_CHARS + " UTF-16 code-unit limit");
        }
        return (int) length;
    }
}
