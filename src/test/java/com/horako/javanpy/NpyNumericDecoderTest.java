package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyNumericDecoderTest {
    @ParameterizedTest
    @CsvSource({
            "1, -128, 127",
            "2, -32768, 32767",
            "4, -2147483648, 2147483647",
            "8, -9223372036854775808, 9223372036854775807"
    })
    void interpretsSignedBoundaries(int width, long minimum, long maximum) {
        assertEquals(minimum, NpyNumericDecoder.signedLong(minimum, width));
        assertEquals(maximum, NpyNumericDecoder.signedLong(maximum, width));
        assertEquals(minimum, NpyNumericDecoder.signedLong(1L << (width * 8 - 1), width));
        assertEquals(-1, NpyNumericDecoder.signedLong(-1, width));
        assertEquals(-2, NpyNumericDecoder.signedLong(-2, width));
        assertEquals(0, NpyNumericDecoder.signedLong(0, width));
        assertEquals(1, NpyNumericDecoder.signedLong(1, width));
        if (width < 8) {
            long bitsOutsideWidth = -1L << (width * 8);
            assertEquals(42, NpyNumericDecoder.signedLong(bitsOutsideWidth | 42, width));
        }
    }

    @ParameterizedTest
    @CsvSource({"1, 255, 128", "2, 65535, 32768", "4, 4294967295, 2147483648"})
    void widensUnsignedIntegersWithoutSignExtension(int width, long maximum, long highBit) {
        assertEquals(maximum, NpyNumericDecoder.unsignedLong(-1, width));
        assertEquals(maximum - 1, NpyNumericDecoder.unsignedLong(-2, width));
        assertEquals(highBit, NpyNumericDecoder.unsignedLong(highBit, width));
        assertEquals(0, NpyNumericDecoder.unsignedLong(0, width));
        assertEquals(1, NpyNumericDecoder.unsignedLong(1, width));
        assertEquals(42, NpyNumericDecoder.unsignedLong((-1L << (width * 8)) | 42, width));
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "0", "1", "9223372036854775807", "9223372036854775808",
            "9223372036854775809", "18364758544493064720", "18446744073709551615"
    })
    void convertsUnsigned64BitsExactly(String decimal) {
        BigInteger expected = new BigInteger(decimal);
        assertEquals(expected, NpyNumericDecoder.unsignedLongToBigInteger(expected.longValue()));
    }

    @Test
    void resolvesDeclaredByteOrderIncludingNativeAndIndependent() {
        assertTrue(NpyNumericDecoder.isLittleEndian(NpyDType.ByteOrder.LITTLE_ENDIAN));
        assertFalse(NpyNumericDecoder.isLittleEndian(NpyDType.ByteOrder.BIG_ENDIAN));
        assertFalse(NpyNumericDecoder.isLittleEndian(NpyDType.ByteOrder.NOT_APPLICABLE));
        assertEquals(ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN,
                NpyNumericDecoder.isLittleEndian(NpyDType.ByteOrder.NATIVE));
        assertThrows(NullPointerException.class, () -> NpyNumericDecoder.isLittleEndian(null));
    }

    @ParameterizedTest
    @EnumSource(NpyDType.ByteOrder.class)
    void assemblesAndReadsBitsAgainstByteBufferOracle(NpyDType.ByteOrder order) throws IOException {
        ByteOrder javaOrder = switch (order) {
            case LITTLE_ENDIAN -> ByteOrder.LITTLE_ENDIAN;
            case BIG_ENDIAN, NOT_APPLICABLE -> ByteOrder.BIG_ENDIAN;
            case NATIVE -> ByteOrder.nativeOrder();
        };
        boolean littleEndian = NpyNumericDecoder.isLittleEndian(order);
        byte[] bytes = {55, (byte) 0x81, 0x23, 0x45, 0x67,
                (byte) 0x89, (byte) 0xab, (byte) 0xcd, (byte) 0xef, 66};
        byte[] original = bytes.clone();
        byte[] scratch = new byte[8];
        for (int width : List.of(1, 2, 4, 8)) {
            ByteBuffer oracle = ByteBuffer.wrap(bytes, 1, width).slice().order(javaOrder);
            long expected = switch (width) {
                case 1 -> Byte.toUnsignedLong(oracle.get());
                case 2 -> Short.toUnsignedLong(oracle.getShort());
                case 4 -> Integer.toUnsignedLong(oracle.getInt());
                default -> oracle.getLong();
            };
            assertEquals(expected, NpyNumericDecoder.bits(bytes, 1, width, littleEndian));
            ProbeInput input = new ProbeInput(Arrays.copyOfRange(bytes, 1, bytes.length));
            input.boundary = width;
            Arrays.fill(scratch, (byte) 90);
            assertEquals(expected, NpyNumericDecoder.readBits(input, scratch, width, littleEndian));
            assertEquals(width, input.calls);
            assertEquals(width, input.position);
            assertFalse(input.closed);
            for (int i = width; i < scratch.length; i++) {
                assertEquals(90, scratch[i]);
            }
            input.boundary = Integer.MAX_VALUE;
            assertEquals(Byte.toUnsignedInt(bytes[width + 1]), input.read());
        }
        assertArrayEquals(original, bytes);
    }

    @Test
    void preservesFloat32SpecialValuesAndRawBits() {
        for (int bits : new int[]{0, 0x80000000, 0x3fc00000, 1, 0x7f7fffff,
                0x7f800000, 0xff800000, 0x7fc12345, 0xffc54321}) {
            assertEquals(bits, Float.floatToRawIntBits(NpyNumericDecoder.floatFromBits(Integer.toUnsignedLong(bits))));
        }
    }

    @Test
    void preservesFloat64SpecialValuesAndRawBits() {
        for (long bits : new long[]{0, 0x8000000000000000L, 0x3ff8000000000000L, 1,
                0x7fefffffffffffffL, 0x7ff0000000000000L, 0xfff0000000000000L,
                0x7ff8123456789abcL, 0xfff8abcdef012345L}) {
            assertEquals(bits, Double.doubleToRawLongBits(NpyNumericDecoder.doubleFromBits(bits)));
        }
    }

    @Test
    void readsOnlyRequestedBytesIntoRequestedDestinationRange() throws IOException {
        ProbeInput input = new ProbeInput(new byte[]{11, 22, 33, 99});
        input.boundary = 3;
        byte[] destination = new byte[8];
        Arrays.fill(destination, (byte) 55);
        NpyNumericDecoder.readFully(input, destination, 2, 3, 10, 4);
        assertArrayEquals(new byte[]{55, 55, 11, 22, 33, 55, 55, 55}, destination);
        assertEquals(3, input.calls);
        assertFalse(input.closed);
        input.boundary = Integer.MAX_VALUE;
        assertEquals(99, input.read());
    }

    @Test
    void zeroLengthReadsDoNotProbeTheStream() throws IOException {
        ProbeInput input = new ProbeInput(new byte[]{99});
        input.boundary = 0;
        NpyNumericDecoder.readFully(input, new byte[0], 0, 0, 0, 0);
        NpyNumericDecoder.readFully(input, new byte[8], 8, 0, Long.MAX_VALUE, Long.MAX_VALUE);
        assertEquals(0, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void truncationPreservesChunkedElementDiagnostics() {
        for (int available = 0; available < 8; available++) {
            ProbeInput input = new ProbeInput(new byte[available]);
            EOFException error = assertThrows(EOFException.class,
                    () -> NpyNumericDecoder.readFully(input, new byte[10], 1, 8, 16, 4));
            assertEquals("Truncated NPY payload: expected 16 bytes for an element, received " + (4 + available),
                    error.getMessage());
            assertEquals(available + 1, input.calls);
            assertFalse(input.closed);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 4, 8})
    void detectsNumericTruncationAtEveryByteInEitherOrder(int width) {
        for (boolean littleEndian : List.of(false, true)) {
            for (int available = 0; available < width; available++) {
                ProbeInput input = new ProbeInput(new byte[available]);
                EOFException error = assertThrows(EOFException.class,
                        () -> NpyNumericDecoder.readBits(input, new byte[8], width, littleEndian));
                assertEquals("Truncated NPY payload: expected " + width + " bytes for an element, received " + available,
                        error.getMessage());
                assertEquals(available + 1, input.calls);
                assertFalse(input.closed);
            }
        }
    }

    @Test
    void exactReadsPreserveTransientIOExceptionIdentityWithoutRetrying() throws IOException {
        for (int failAt = 0; failAt < 8; failAt++) {
            ProbeInput input = new ProbeInput(new byte[8]);
            input.failAt = failAt;
            assertSame(input.failure, assertThrows(IOException.class,
                    () -> NpyNumericDecoder.readFully(input, new byte[8], 0, 8, 8, 0)));
            assertEquals(failAt, input.position);
            assertEquals(failAt + 1, input.calls);
            assertFalse(input.closed);
            assertEquals(0, input.read());
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 4, 8})
    void numericReadsPreserveTransientFailuresAtEveryByte(int width) {
        for (boolean littleEndian : List.of(false, true)) {
            for (int failAt = 0; failAt < width; failAt++) {
                ProbeInput input = new ProbeInput(new byte[8]);
                input.failAt = failAt;
                assertSame(input.failure, assertThrows(IOException.class,
                        () -> NpyNumericDecoder.readBits(input, new byte[8], width, littleEndian)));
                assertEquals(failAt, input.position);
                assertEquals(failAt + 1, input.calls);
                assertFalse(input.closed);
            }
        }
    }

    @Test
    void preservesIOExceptionIdentityEvenWhenUnderlyingFailureIsAnEOFException() {
        ProbeInput input = new ProbeInput(new byte[8]);
        input.failAt = 3;
        input.failure = new EOFException("underlying stream failure");
        assertSame(input.failure, assertThrows(IOException.class,
                () -> NpyNumericDecoder.readBits(input, new byte[8], 8, true)));
        assertEquals(4, input.calls);
    }

    @Test
    void shortBulkStreamsAreReadWithoutCallingBulkMethods() throws IOException {
        ShortBulkInput demonstration = new ShortBulkInput(new byte[8]);
        assertEquals(2, demonstration.read(new byte[8], 0, 8));
        ShortBulkInput input = new ShortBulkInput(new byte[]{1, 2, 3, 4, 5, 6, 7, 8, 99});
        input.boundary = 8;
        assertEquals(0x04030201, NpyNumericDecoder.readBits(input, new byte[8], 4, true));
        byte[] destination = new byte[4];
        NpyNumericDecoder.readFully(input, destination, 0, 4, 4, 0);
        assertArrayEquals(new byte[]{5, 6, 7, 8}, destination);
        assertEquals(8, input.calls);
        assertEquals(0, input.bulkCalls);
        assertFalse(input.closed);
    }

    @Test
    void supportsMixedFieldWidthsAndOrdersOnOneStreamWithSharedScratch() throws IOException {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        bytes.writeBytes(new byte[]{(byte) 0xff, (byte) 0xff, (byte) 0xfe,
                (byte) 0xff, (byte) 0xff, (byte) 0xff, (byte) 0xff,
                0x3f, (byte) 0xc0, 0, 0});
        bytes.writeBytes(ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(-2.5).array());
        bytes.write(99);
        ProbeInput input = new ProbeInput(bytes.toByteArray());
        input.boundary = bytes.size() - 1;
        byte[] scratch = new byte[8];
        String[] descriptors = {"|u1", ">i2", "<u4", ">f4", "=f8"};
        long[] bits = new long[descriptors.length];
        for (int i = 0; i < descriptors.length; i++) {
            NpyDType dtype = NpyDType.parse(descriptors[i]);
            bits[i] = NpyNumericDecoder.readBits(input, scratch, (int) dtype.itemWidthBytes(),
                    NpyNumericDecoder.isLittleEndian(dtype.byteOrder()));
        }
        assertEquals(255, NpyNumericDecoder.unsignedLong(bits[0], 1));
        assertEquals(-2, NpyNumericDecoder.signedLong(bits[1], 2));
        assertEquals(4294967295L, NpyNumericDecoder.unsignedLong(bits[2], 4));
        assertEquals(1.5f, NpyNumericDecoder.floatFromBits(bits[3]));
        assertEquals(-2.5, NpyNumericDecoder.doubleFromBits(bits[4]));
        assertEquals(input.boundary, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void invalidNumericWidthsAndRangesFailBeforeReading() {
        ProbeInput input = new ProbeInput(new byte[8]);
        input.boundary = 0;
        for (int width : List.of(-1, 0, 3, 5, 7, 9, Integer.MAX_VALUE)) {
            assertThrows(IllegalArgumentException.class,
                    () -> NpyNumericDecoder.readBits(input, new byte[8], width, true));
            assertThrows(IllegalArgumentException.class,
                    () -> NpyNumericDecoder.bits(new byte[8], 0, width, false));
            assertThrows(IllegalArgumentException.class, () -> NpyNumericDecoder.signedLong(0, width));
            assertThrows(IllegalArgumentException.class, () -> NpyNumericDecoder.unsignedLong(0, width));
        }
        assertThrows(IllegalArgumentException.class, () -> NpyNumericDecoder.unsignedLong(-1, 8));
        assertThrows(IndexOutOfBoundsException.class,
                () -> NpyNumericDecoder.readBits(input, new byte[7], 8, true));
        assertThrows(IndexOutOfBoundsException.class,
                () -> NpyNumericDecoder.bits(new byte[8], 1, 8, true));
        assertThrows(IndexOutOfBoundsException.class,
                () -> NpyNumericDecoder.readFully(input, new byte[8], 7, 2, 8, 0));
        assertThrows(IndexOutOfBoundsException.class,
                () -> NpyNumericDecoder.readFully(input, new byte[8], 0, -1, 8, 0));
        for (long[] range : List.of(new long[]{-1, 0}, new long[]{8, -1},
                new long[]{8, 9}, new long[]{8, 8}, new long[]{Long.MAX_VALUE, Long.MAX_VALUE})) {
            assertThrows(IllegalArgumentException.class,
                    () -> NpyNumericDecoder.readFully(input, new byte[8], 0, 1, range[0], range[1]));
        }
        assertThrows(NullPointerException.class, () -> NpyNumericDecoder.readBits(null, new byte[8], 8, true));
        assertThrows(NullPointerException.class, () -> NpyNumericDecoder.readBits(input, null, 8, true));
        assertEquals(0, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void scalarDecoderRetainsPermanentFailureStateForTransientSingleByteStreams() {
        List<NumericRead> operations = List.of(
                new NumericRead("<i8", NpyValueDecoder::readLong),
                new NumericRead(">u4", NpyValueDecoder::readLong),
                new NumericRead("<u8", NpyValueDecoder::readUnsignedLong),
                new NumericRead(">u8", NpyValueDecoder::readUnsignedLongBits),
                new NumericRead("<f4", NpyValueDecoder::readFloat),
                new NumericRead(">f8", NpyValueDecoder::readDouble),
                new NumericRead("|b1", NpyValueDecoder::readBoolean));
        for (NumericRead operation : operations) {
            NpyDType dtype = NpyDType.parse(operation.descriptor());
            for (int failAt = 0; failAt < dtype.itemWidthBytes(); failAt++) {
                ProbeInput input = new ProbeInput(new byte[8]);
                input.failAt = failAt;
                NpyValueDecoder decoder = new NpyValueDecoder(input, dtype, 1);
                assertSame(input.failure, assertThrows(IOException.class, () -> operation.read().run(decoder)));
                int calls = input.calls;
                assertSame(input.failure, decoder.failure());
                assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::hasNext).getCause());
                for (NumericRead other : operations) {
                    assertSame(input.failure,
                            assertThrows(IllegalStateException.class, () -> other.read().run(decoder)).getCause());
                }
                assertEquals(calls, input.calls);
                assertFalse(input.closed);
            }
        }
    }

    private record NumericRead(String descriptor, ReadOperation read) {
    }

    @FunctionalInterface
    private interface ReadOperation {
        void run(NpyValueDecoder decoder) throws IOException;
    }

    private static class ProbeInput extends InputStream {
        final byte[] bytes;
        IOException failure = new IOException("transient read failure");
        int position;
        int calls;
        int boundary = Integer.MAX_VALUE;
        int failAt = -1;
        boolean failed;
        boolean closed;

        ProbeInput(byte[] bytes) {
            this.bytes = bytes;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position >= boundary) {
                throw new AssertionError("Read beyond explicitly requested bytes");
            }
            if (position == failAt && !failed) {
                failed = true;
                throw failure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
        }

        @Override
        public long skip(long count) {
            throw new AssertionError("Seeking is not allowed");
        }

        @Override
        public void mark(int limit) {
            throw new AssertionError("Mark is not allowed");
        }

        @Override
        public void reset() {
            throw new AssertionError("Reset is not allowed");
        }

        @Override
        public void close() {
            closed = true;
            throw new AssertionError("Caller stream must not be closed");
        }
    }

    private static final class ShortBulkInput extends ProbeInput {
        private int bulkCalls;

        private ShortBulkInput(byte[] bytes) {
            super(bytes);
        }

        @Override
        public int read(byte[] destination, int offset, int length) throws IOException {
            bulkCalls++;
            int count = 0;
            while (count < Math.min(2, length)) {
                int next = read();
                if (next < 0) {
                    return count == 0 ? -1 : count;
                }
                destination[offset + count++] = (byte) next;
            }
            return count;
        }
    }
}
