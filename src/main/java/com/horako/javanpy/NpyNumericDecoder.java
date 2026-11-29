package com.horako.javanpy;

import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Stateless numeric decoding operations. Callers own streams, scratch storage,
 * dtype compatibility checks, element counts and failure state.
 */
final class NpyNumericDecoder {
    private NpyNumericDecoder() {
    }

    static boolean isLittleEndian(NpyDType.ByteOrder order) {
        return switch (order) {
            case LITTLE_ENDIAN -> true;
            case BIG_ENDIAN, NOT_APPLICABLE -> false;
            case NATIVE -> ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN;
        };
    }

    /**
     * Reads exactly length bytes. Element width and prior offset preserve
     * truncation diagnostics when an element is read in chunks.
     */
    static void readFully(InputStream input, byte[] destination, int destinationOffset, int length,
                          long elementWidth, long elementOffset) throws IOException {
        Objects.requireNonNull(input, "input");
        Objects.checkFromIndexSize(destinationOffset, length, destination.length);
        if (elementOffset < 0 || elementOffset > elementWidth
                || length > elementWidth - elementOffset) {
            throw new IllegalArgumentException("Read range exceeds the element boundary");
        }
        // InputStream's inherited bulk reads can suppress transient failures after partial progress.
        for (int received = 0; received < length; received++) {
            int next = input.read();
            if (next < 0) {
                throw new EOFException("Truncated NPY payload: expected " + elementWidth
                        + " bytes for an element, received " + (elementOffset + received));
            }
            destination[destinationOffset + received] = (byte) next;
        }
    }

    static long readBits(InputStream input, byte[] scratch, int width, boolean littleEndian) throws IOException {
        checkWidth(width);
        readFully(input, scratch, 0, width, width, 0);
        return bits(scratch, 0, width, littleEndian);
    }

    static long bits(byte[] bytes, int offset, int width, boolean littleEndian) {
        checkWidth(width);
        Objects.checkFromIndexSize(offset, width, bytes.length);
        long bits = 0;
        for (int i = 0; i < width; i++) {
            int index = littleEndian ? offset + width - 1 - i : offset + i;
            bits = (bits << Byte.SIZE) | Byte.toUnsignedLong(bytes[index]);
        }
        return bits;
    }

    static long signedLong(long bits, int width) {
        return switch (width) {
            case 1 -> (byte) bits;
            case 2 -> (short) bits;
            case 4 -> (int) bits;
            case 8 -> bits;
            default -> throw new IllegalArgumentException("Unsupported signed integer width: " + width);
        };
    }

    static long unsignedLong(long bits, int width) {
        return switch (width) {
            case 1 -> Byte.toUnsignedLong((byte) bits);
            case 2 -> Short.toUnsignedLong((short) bits);
            case 4 -> Integer.toUnsignedLong((int) bits);
            default -> throw new IllegalArgumentException("Unsigned long widening requires a 1, 2 or 4 byte integer");
        };
    }

    static BigInteger unsignedLongToBigInteger(long bits) {
        BigInteger value = BigInteger.valueOf(bits & Long.MAX_VALUE);
        return bits < 0 ? value.setBit(Long.SIZE - 1) : value;
    }

    static float floatFromBits(long bits) {
        return Float.intBitsToFloat((int) bits);
    }

    static double doubleFromBits(long bits) {
        return Double.longBitsToDouble(bits);
    }

    private static void checkWidth(int width) {
        if (width != 1 && width != 2 && width != 4 && width != 8) {
            throw new IllegalArgumentException("Numeric width must be 1, 2, 4 or 8 bytes");
        }
    }
}
