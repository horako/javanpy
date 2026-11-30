package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.*;

class NpyArrayTest {
    @Test
    void numpyMatricesHaveIdenticalLogicalCoordinatesAndPhysicalExports() throws IOException {
        for (int version = 1; version <= 3; version++) {
            for (boolean fortran : List.of(false, true)) {
                String name = "v" + version + "_matrix_" + (fortran ? "fortran" : "c") + ".npy";
                NpyArray array = fixture("npy-header", name);
                assertEquals(NpyVersion.values()[version - 1], array.version());
                assertEquals(List.of(2L, 3L), array.shape());
                assertEquals(array.shape(), array.header().shape());
                assertEquals(2, array.rank());
                assertEquals(6, array.elementCount());
                assertEquals(fortran, array.fortranOrder());
                assertEquals("<i4", array.dtype().descriptor());
                for (int row = 0; row < 2; row++) {
                    for (int column = 0; column < 3; column++) {
                        assertEquals(row * 3 + column + 1, array.getLong(row, column));
                    }
                }
                assertArrayEquals(fortran ? new long[]{1, 4, 2, 5, 3, 6} : new long[]{1, 2, 3, 4, 5, 6},
                        array.toLongArray());
                assertThrows(UnsupportedOperationException.class, () -> array.shape().set(0, 9L));
            }
        }
    }

    @Test
    void arbitraryRankAndSingletonAxesUseCAndFortranStrides() throws IOException {
        for (boolean fortran : List.of(false, true)) {
            byte[] physical = new byte[24];
            for (int i = 0; i < physical.length; i++) {
                physical[i] = (byte) i;
            }
            NpyArray array = read("|u1", "(2, 1, 3, 4)", fortran, physical);
            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 3; b++) {
                    for (int c = 0; c < 4; c++) {
                        assertEquals(fortran ? a + 2 * b + 6 * c : 12 * a + 4 * b + c,
                                array.getLong(a, 0, b, c));
                    }
                }
            }
        }
    }

    @Test
    void numpyScalarAndEmptyFixturesRetainShapeAndElementCount() throws IOException {
        NpyArray scalar = fixture("npy-header", "v1_scalar.npy");
        assertEquals(List.of(), scalar.shape());
        assertEquals(0, scalar.rank());
        assertEquals(1, scalar.elementCount());
        assertEquals(7, scalar.getLong());
        assertArrayEquals(new long[]{7}, scalar.toLongArray());

        NpyArray empty = fixture("npy-header", "v1_empty.npy");
        assertEquals(List.of(2L, 0L, 3L), empty.shape());
        assertEquals(">i8", empty.dtype().descriptor());
        assertEquals(3, empty.rank());
        assertEquals(0, empty.elementCount());
        assertArrayEquals(new long[0], empty.toLongArray());
        assertThrows(IndexOutOfBoundsException.class, () -> empty.getLong(0, 0, 0));
    }

    @Test
    void numpyHigherRankFixturesHaveIdenticalLogicalCoordinatesInBothOrders() throws IOException {
        NpyArray cOrder = fixture("npy-header", "v1_tensor_c.npy");
        NpyArray fortran = fixture("npy-header", "v1_tensor_fortran.npy");
        assertFalse(cOrder.fortranOrder());
        assertTrue(fortran.fortranOrder());
        assertFalse(java.util.Arrays.equals(cOrder.toLongArray(), fortran.toLongArray()));
        for (NpyArray array : List.of(cOrder, fortran)) {
            assertEquals(List.of(2L, 1L, 3L, 4L), array.shape());
            assertEquals(">i4", array.dtype().descriptor());
            assertEquals(4, array.rank());
            assertEquals(24, array.elementCount());
            for (int a = 0; a < 2; a++) {
                for (int b = 0; b < 3; b++) {
                    for (int c = 0; c < 4; c++) {
                        assertEquals(100 * a + 10 * b + c, array.getLong(a, 0, b, c));
                    }
                }
            }
        }
    }

    @Test
    void scalarsEmptyAndOneDimensionalArrays() throws IOException {
        NpyArray scalar = read("|i1", "()", false, new byte[]{-7});
        assertEquals(0, scalar.rank());
        assertEquals(1, scalar.elementCount());
        assertEquals(List.of(), scalar.shape());
        assertEquals(-7, scalar.getLong());
        assertThrows(IllegalArgumentException.class, () -> scalar.getLong(0));
        NpyArray vector = read("|u1", "(3,)", true, new byte[]{0, 1, -1});
        assertEquals(255, vector.getLong(2));
        for (boolean fortran : List.of(false, true)) {
            for (String shape : List.of("(0,)", "(9223372036854775807, 2, 0)",
                    "(0, 2, 9223372036854775807)", "(2, 0, 3)")) {
                ProbeInput input = new ProbeInput(npy("|i1", shape, fortran, new byte[]{99}));
                NpyArray array = NpyReader.read(input);
                assertEquals(0, array.elementCount());
                assertArrayEquals(new long[0], array.toLongArray());
                assertThrows(IndexOutOfBoundsException.class, () -> array.getLong(new long[array.rank()]));
                assertEquals(input.data.length - 1, input.position);
                assertEquals(99, input.read());
            }
        }
    }

    @Test
    void allIntegerWidthsAndOrdersRetainExactValues() throws IOException {
        for (String marker : List.of("<", ">", "=", "", "|")) {
            for (int width : List.of(1, 2, 4, 8)) {
                if (marker.equals("|") && width != 1) {
                    continue;
                }
                long min = Long.MIN_VALUE >> (64 - width * 8);
                long max = Long.MAX_VALUE >> (64 - width * 8);
                NpyArray signed = read(marker + "i" + width, "(3,)", false,
                        bytes(width, marker, min, 0, max));
                assertArrayEquals(new long[]{min, 0, max}, signed.toLongArray());
                assertEquals(min, signed.getLong(0));
                assertEquals(max, signed.getLong(2));
                NpyArray unsigned = read(marker + "u" + width, "(5,)", false,
                        bytes(width, marker, 0, 1, Long.MAX_VALUE, Long.MIN_VALUE, -1));
                if (width == 8) {
                    assertArrayEquals(new long[]{0, 1, Long.MAX_VALUE, Long.MIN_VALUE, -1},
                            unsigned.toUnsignedLongBitsArray());
                    assertEquals(BigInteger.ONE.shiftLeft(63), unsigned.getUnsignedLong(3));
                    assertEquals(BigInteger.ONE.shiftLeft(64).subtract(BigInteger.ONE),
                            unsigned.getUnsignedLong(4));
                    assertEquals(Long.MIN_VALUE, unsigned.getUnsignedLongBits(3));
                    assertThrows(IllegalArgumentException.class, () -> unsigned.getLong(0));
                } else {
                    long unsignedMax = (1L << (width * 8)) - 1;
                    assertArrayEquals(new long[]{0, 1, unsignedMax, 0, unsignedMax}, unsigned.toLongArray());
                }
            }
        }
    }

    @Test
    void numpyNumericAndBooleanFixtures() throws IOException {
        for (String order : List.of("le", "be")) {
            for (int width : List.of(16, 32)) {
                assertArrayEquals(width == 16 ? new long[]{0x1234, -0x1234}
                                : new long[]{0x12345678, -0x1234567},
                        fixture("npy-values", "int" + width + "_" + order + ".npy").toLongArray());
            }
            NpyArray unsigned = fixture("npy-values", "uint64_mixed_" + order + ".npy");
            assertEquals(new BigInteger("0123456789ABCDEF", 16), unsigned.getUnsignedLong(0));
            assertEquals(new BigInteger("FEDCBA9876543210", 16), unsigned.getUnsignedLong(1));
        }
        NpyArray boundaries = fixture("npy-values", "uint64_be.npy");
        long[] bits = {0, 1, Long.MAX_VALUE, Long.MIN_VALUE, -1};
        assertArrayEquals(bits, boundaries.toUnsignedLongBitsArray());
        for (int i = 0; i < bits.length; i++) {
            assertEquals(new BigInteger(Long.toUnsignedString(bits[i])), boundaries.getUnsignedLong(i));
        }
        assertArrayEquals(new boolean[]{false, true, false, true},
                fixture("npy-values", "bool.npy").toBooleanArray());
        assertArrayEquals(new boolean[]{false, true, true, true},
                fixture("npy-values", "bool_noncanonical.npy").toBooleanArray());
        assertTrue(fixture("npy-values", "bool_noncanonical.npy").getBoolean(2));
        NpyArray floats = fixture("npy-values", "float32_le.npy");
        NpyArray doubles = fixture("npy-values", "float64_be.npy");
        double[] expected = {0, -0.0, 1.5, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN};
        for (int i = 0; i < expected.length; i++) {
            assertEquals((float) expected[i], floats.getFloat(i));
            assertEquals(expected[i], doubles.getDouble(i));
        }
    }

    @Test
    void floatingPointRawBitsSurviveAllOrders() throws IOException {
        long[] floatBits = {0, 0x80000000L, 1, 0x7f800000L, 0xff800000L, 0x7fc12345L};
        long[] doubleBits = {0, Long.MIN_VALUE, 1, 0x7ff0000000000000L,
                0xfff0000000000000L, 0x7ff8123456789abcL};
        for (String marker : List.of("<", ">", "=", "")) {
            NpyArray floats = read(marker + "f4", "(6,)", false, bytes(4, marker, floatBits));
            NpyArray doubles = read(marker + "f8", "(6,)", false, bytes(8, marker, doubleBits));
            for (int i = 0; i < 6; i++) {
                assertEquals((int) floatBits[i], Float.floatToRawIntBits(floats.getFloat(i)));
                assertEquals((int) floatBits[i], Float.floatToRawIntBits(floats.toFloatArray()[i]));
                assertEquals(doubleBits[i], Double.doubleToRawLongBits(doubles.getDouble(i)));
                assertEquals(doubleBits[i], Double.doubleToRawLongBits(doubles.toDoubleArray()[i]));
            }
        }
    }

    @Test
    void exportsAreDefensiveAndAccessorsRejectIncompatibleDtypes() throws IOException {
        List<String> descriptors = List.of("|i1", "|u1", "<u8", "<f4", ">f8", "|b1");
        List<Consumer<NpyArray>> getters = List.of(a -> a.getLong(0), a -> a.getUnsignedLong(0),
                a -> a.getUnsignedLongBits(0), a -> a.getFloat(0), a -> a.getDouble(0), a -> a.getBoolean(0));
        List<Consumer<NpyArray>> exports = List.of(a -> a.toLongArray(), a -> a.toUnsignedLongBitsArray(),
                a -> a.toFloatArray(), a -> a.toDoubleArray(), a -> a.toBooleanArray());
        int[] compatibleGetters = {0, 0, 1, 3, 4, 5};
        int[] compatibleExports = {0, 0, 1, 2, 3, 4};
        for (int i = 0; i < descriptors.size(); i++) {
            String descriptor = descriptors.get(i);
            NpyArray array = read(descriptor, "(1,)", false,
                    new byte[Math.toIntExact(NpyDType.parse(descriptor).itemWidthBytes())]);
            for (int j = 0; j < getters.size(); j++) {
                if (j != compatibleGetters[i] && !(i == 2 && j == 2)) {
                    Consumer<NpyArray> getter = getters.get(j);
                    assertThrows(IllegalArgumentException.class, () -> getter.accept(array));
                }
            }
            for (int j = 0; j < exports.size(); j++) {
                if (j != compatibleExports[i]) {
                    Consumer<NpyArray> export = exports.get(j);
                    assertThrows(IllegalArgumentException.class, () -> export.accept(array));
                }
            }
            switch (i) {
                case 0, 1 -> {
                    array.toLongArray()[0] = 9;
                    assertEquals(0, array.getLong(0));
                }
                case 2 -> {
                    array.toUnsignedLongBitsArray()[0] = -1;
                    assertEquals(BigInteger.ZERO, array.getUnsignedLong(0));
                }
                case 3 -> {
                    array.toFloatArray()[0] = 9;
                    assertEquals(0, array.getFloat(0));
                }
                case 4 -> {
                    array.toDoubleArray()[0] = 9;
                    assertEquals(0, array.getDouble(0));
                }
                case 5 -> {
                    array.toBooleanArray()[0] = true;
                    assertFalse(array.getBoolean(0));
                }
                default -> fail("Unexpected dtype");
            }
        }
    }

    @Test
    void validatesCompatibilityBeforeIndicesAndChecksEveryCoordinate() throws IOException {
        NpyArray array = read("|i1", "(2, 3)", false, new byte[6]);
        assertThrows(NullPointerException.class, () -> array.getLong((long[]) null));
        assertThrows(IllegalArgumentException.class, () -> array.getFloat((long[]) null));
        assertThrows(IllegalArgumentException.class, () -> array.getLong(0));
        assertThrows(IllegalArgumentException.class, () -> array.getLong(0, 0, 0));
        for (long[] indices : List.of(new long[]{-1, 0}, new long[]{0, -1}, new long[]{2, 0},
                new long[]{0, 3}, new long[]{Long.MAX_VALUE, 0}, new long[]{0, Long.MIN_VALUE})) {
            assertThrows(IndexOutOfBoundsException.class, () -> array.getLong(indices));
        }
        long[] indices = {1, 2};
        assertEquals(0, array.getLong(indices));
        indices[0] = -1;
        assertEquals(0, array.getLong(1, 2));
    }

    @Test
    void allocationValidationAccountsForRepresentationAndStridesWithoutAllocating() throws IOException {
        long budget = 256L * 1024 * 1024;
        NpyReadOptions options = new NpyReadOptions(false, budget);
        assertEquals(268435456L, budget);
        for (String descriptor : List.of("|i1", "<i8", "|u1", "<u8", "<f4", ">f8", "|b1")) {
            NpyDType dtype = NpyDType.parse(descriptor);
            int width = descriptor.contains("f4") ? 4 : descriptor.contains("b1") ? 1 : 8;
            for (int rank : List.of(0, 1, 7)) {
                long maximum = (budget - (long) rank * 8) / width;
                assertEquals(maximum, NpyArray.checkedLength(dtype, maximum, rank, options));
                assertThrows(IOException.class, () -> NpyArray.checkedLength(dtype, maximum + 1, rank, options));
            }
            assertThrows(IOException.class, () -> NpyArray.checkedLength(dtype, Long.MAX_VALUE, 1));
            assertThrows(IOException.class, () -> NpyArray.checkedLength(dtype, 1L + Integer.MAX_VALUE, 0));
            assertThrows(IOException.class, () -> NpyArray.checkedLength(dtype, 0, Integer.MAX_VALUE, options));
        }
    }

    @Test
    void rejectsUnsupportedAndExcessiveArraysBeforeReadingPayload() throws IOException {
        for (String descriptor : List.of("|O", "|V1", "<f2")) {
            for (String shape : List.of("(0,)", "(1,)")) {
                assertRejectedAtPayload(descriptor, shape);
            }
        }
        for (String shape : List.of("(33554432,)", "(2147483648,)",
                "(9223372036854775807, 2)", "(4611686018427387904,)")) {
            assertRejectedAtPayload("|i1", shape);
        }
        assertRejectedAtPayload("<f8", "(33554432,)");
        assertRejectedAtPayload("|b1", "(268435456,)");
    }

    @Test
    void callerStreamsRemainOpenWithExactPayloadBoundariesAndOptions() throws IOException {
        ByteArrayOutputStream combined = new ByteArrayOutputStream();
        combined.write(npy("|i1", "()", false, new byte[]{7}));
        combined.write(npy("|i1", "()", true, new byte[]{8}));
        ProbeInput input = new ProbeInput(combined.toByteArray());
        assertEquals(7, NpyReader.read(input).getLong());
        assertEquals(8, NpyReader.read(input, new NpyReadOptions(true)).getLong());
        assertEquals(-1, input.read());
        assertEquals(0, input.closeCalls);
        ProbeInput invalid = new ProbeInput(new byte[]{1});
        assertThrows(EOFException.class, () -> NpyReader.read(invalid));
        assertEquals(0, invalid.closeCalls);
        assertThrows(NullPointerException.class, () -> NpyReader.read((InputStream) null));
        assertThrows(NullPointerException.class, () -> NpyReader.read(input, null));
        assertThrows(NullPointerException.class, () -> NpyReader.read(TrackingPath.forInput(input), null));
        assertEquals(0, input.closeCalls);
    }

    @Test
    void failuresPropagateWithoutFurtherReadsEvenForTransientSingleByteStreams() throws IOException {
        for (String dtype : List.of("|i1", "<i8", "<u8", "<f4", ">f8", "|b1")) {
            int width = Math.toIntExact(NpyDType.parse(dtype).itemWidthBytes());
            byte[] data = npy(dtype, "(2,)", false, new byte[width * 2]);
            int headerLength = data.length - width * 2;
            for (int offset = 0; offset < width * 2; offset++) {
                ProbeInput transientFailure = new ProbeInput(data);
                transientFailure.failAt = headerLength + offset;
                assertSame(transientFailure.failure,
                        assertThrows(IOException.class, () -> NpyReader.read(transientFailure)));
                assertEquals(headerLength + offset + 1, transientFailure.calls);
                assertEquals(0, transientFailure.closeCalls);
                ProbeInput truncated = new ProbeInput(java.util.Arrays.copyOf(data, headerLength + offset));
                assertThrows(EOFException.class, () -> NpyReader.read(truncated));
                assertEquals(0, truncated.closeCalls);
            }
        }
    }

    @Test
    void rawUnsignedDecoderFailurePermanentlyInvalidatesWithoutAdditionalReads() throws IOException {
        ProbeInput input = new ProbeInput(new byte[8]);
        input.failAt = 3;
        NpyValueDecoder decoder = new NpyValueDecoder(input, NpyDType.parse("<u8"), 1);
        assertSame(input.failure, assertThrows(IOException.class, decoder::readUnsignedLongBits));
        int calls = input.calls;
        assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::hasNext).getCause());
        assertSame(input.failure,
                assertThrows(IllegalStateException.class, decoder::readUnsignedLongBits).getCause());
        assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::readUnsignedLong).getCause());
        assertEquals(calls, input.calls);
    }

    @Test
    void pathClosesOnSuccessRejectionTruncationAndReadFailure(@TempDir Path temp) throws IOException {
        Path path = temp.resolve("array.npy");
        Files.write(path, npy("|i1", "()", false, new byte[]{7}));
        assertEquals(7, NpyReader.read(path).getLong());
        assertEquals(7, NpyReader.read(path, new NpyReadOptions(true)).getLong());
        for (byte[] data : List.of(npy("|i1", "()", false, new byte[]{7}),
                npy("|i1", "()", false, new byte[0]), npy("|O", "(0,)", false, new byte[0]),
                npy("|i1", "(2147483648,)", false, new byte[0]), new byte[]{1})) {
            ProbeInput input = new ProbeInput(data);
            if (data.length > 1 && data[data.length - 1] == 7) {
                assertEquals(7, NpyReader.read(TrackingPath.forInput(input)).getLong());
            } else {
                assertThrows(IOException.class, () -> NpyReader.read(TrackingPath.forInput(input)));
            }
            assertEquals(1, input.closeCalls);
        }
        ProbeInput failedBoth = new ProbeInput(npy("<u8", "()", false, new byte[8]));
        failedBoth.failAt = failedBoth.data.length - 4;
        failedBoth.closeFailure = new IOException("close failed");
        IOException error = assertThrows(IOException.class, () -> NpyReader.read(TrackingPath.forInput(failedBoth)));
        assertSame(failedBoth.failure, error);
        assertArrayEquals(new Throwable[]{failedBoth.closeFailure}, error.getSuppressed());
        assertEquals(1, failedBoth.closeCalls);
        ProbeInput failedClose = new ProbeInput(npy("|i1", "()", false, new byte[]{1}));
        failedClose.closeFailure = new IOException("close failed");
        assertSame(failedClose.closeFailure,
                assertThrows(IOException.class, () -> NpyReader.read(TrackingPath.forInput(failedClose))));
    }

    @Test
    void pathPreservesIdenticalHeaderReadAndCloseFailure() throws IOException {
        assertPathReadAndCloseFailures(false, true);
    }

    @Test
    void pathPreservesIdenticalPayloadReadAndCloseFailure() throws IOException {
        assertPathReadAndCloseFailures(true, true);
    }

    @Test
    void pathSuppressesDistinctHeaderCloseFailure() throws IOException {
        assertPathReadAndCloseFailures(false, false);
    }

    @Test
    void pathSuppressesDistinctPayloadCloseFailure() throws IOException {
        assertPathReadAndCloseFailures(true, false);
    }

    @Test
    void callerStreamIsNeverClosedAfterHeaderOrPayloadFailure() throws IOException {
        byte[] data = npy("<u8", "(2,)", false, new byte[17]);
        int headerLength = data.length - 17;
        for (int failAt : List.of(headerLength - 3, headerLength + 11)) {
            for (boolean withOptions : List.of(false, true)) {
                ProbeInput input = new ProbeInput(data);
                input.failAt = failAt;
                input.closeFailure = input.failure;
                IOException actual = assertThrows(IOException.class, () -> {
                    if (withOptions) {
                        NpyReader.read(input, NpyReadOptions.DEFAULT);
                    } else {
                        NpyReader.read(input);
                    }
                });
                assertSame(input.failure, actual);
                assertEquals(0, actual.getSuppressed().length);
                assertEquals(0, input.closeCalls);
                assertEquals(failAt, input.position);
                assertEquals(failAt + 1, input.calls);
            }
        }
    }

    @Test
    void pathPropagatesCloseFailureAfterSuccessfulReadWithoutReadingTrailingByte() throws IOException {
        byte[] data = npy("<u8", "(2,)", false, new byte[17]);
        for (boolean withOptions : List.of(false, true)) {
            ProbeInput input = new ProbeInput(data);
            input.closeFailure = new IOException("close failed after successful read");
            IOException actual = assertThrows(IOException.class, () -> {
                if (withOptions) {
                    NpyReader.read(TrackingPath.forInput(input), NpyReadOptions.DEFAULT);
                } else {
                    NpyReader.read(TrackingPath.forInput(input));
                }
            });
            assertSame(input.closeFailure, actual);
            assertEquals(0, actual.getSuppressed().length);
            assertEquals(1, input.closeCalls);
            assertEquals(data.length - 1, input.position);
            assertEquals(data.length - 1, input.calls);
        }
    }

    @Test
    void streamingOpenPreservesIdenticalHeaderReadAndCloseFailure() throws IOException {
        byte[] data = npy("<u8", "(2,)", false, new byte[17]);
        int failAt = data.length - 17 - 3;
        ProbeInput input = new ProbeInput(data);
        input.failAt = failAt;
        input.closeFailure = input.failure;
        assertSame(input.failure,
                assertThrows(IOException.class, () -> NpyReader.open(TrackingPath.forInput(input))));
        assertEquals(0, input.failure.getSuppressed().length);
        assertEquals(1, input.closeCalls);
        assertEquals(failAt, input.position);
        assertEquals(failAt + 1, input.calls);
    }

    private static void assertPathReadAndCloseFailures(boolean payloadFailure, boolean sameFailure)
            throws IOException {
        byte[] data = npy("<u8", "(2,)", false, new byte[17]);
        int headerLength = data.length - 17;
        int failAt = payloadFailure ? headerLength + 11 : headerLength - 3;
        for (boolean withOptions : List.of(false, true)) {
            ProbeInput input = new ProbeInput(data);
            input.failAt = failAt;
            input.closeFailure = sameFailure ? input.failure : new IOException("distinct close failure");
            IOException actual = assertThrows(IOException.class, () -> {
                if (withOptions) {
                    NpyReader.read(TrackingPath.forInput(input), NpyReadOptions.DEFAULT);
                } else {
                    NpyReader.read(TrackingPath.forInput(input));
                }
            });
            assertSame(input.failure, actual);
            assertArrayEquals(sameFailure ? new Throwable[0] : new Throwable[]{input.closeFailure},
                    actual.getSuppressed());
            assertEquals(1, input.closeCalls);
            assertEquals(failAt, input.position);
            assertEquals(failAt + 1, input.calls);
        }
    }

    private static void assertRejectedAtPayload(String descriptor, String shape) throws IOException {
        ProbeInput input = new ProbeInput(npy(descriptor, shape, false, new byte[]{99}));
        IOException failure = assertThrows(IOException.class,
                () -> NpyReader.read(input, new NpyReadOptions(false, 256L * 1024 * 1024)), descriptor + shape);
        assertNotNull(failure.getMessage());
        assertEquals(input.data.length - 1, input.position);
        assertEquals(0, input.closeCalls);
        assertEquals(99, input.read());
    }

    private static NpyArray fixture(String directory, String name) throws IOException {
        try (InputStream input = NpyArrayTest.class.getResourceAsStream(
                "/com/horako/javanpy/" + directory + "/" + name)) {
            assertNotNull(input, name);
            return NpyReader.read(input);
        }
    }

    private static NpyArray read(String descriptor, String shape, boolean fortran, byte[] payload) throws IOException {
        return NpyReader.read(new ByteArrayInputStream(npy(descriptor, shape, fortran, payload)));
    }

    private static byte[] npy(String descriptor, String shape, boolean fortran, byte[] payload) throws IOException {
        byte[] header = ("{'descr': '" + descriptor + "', 'fortran_order': "
                + (fortran ? "True" : "False") + ", 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.US_ASCII);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                (byte) header.length, (byte) (header.length >>> 8)});
        output.write(header);
        output.write(payload);
        return output.toByteArray();
    }

    private static byte[] bytes(int width, String marker, long... values) throws IOException {
        boolean little = marker.equals("<")
                || (!marker.equals(">") && ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        for (long value : values) {
            for (int i = 0; i < width; i++) {
                output.write((int) (value >>> ((little ? i : width - 1 - i) * 8)));
            }
        }
        return output.toByteArray();
    }

    private static final class ProbeInput extends InputStream {
        private final byte[] data;
        private final IOException failure = new IOException("transient read failure");
        private int failAt = -1;
        private int position;
        private int calls;
        private int closeCalls;
        private IOException closeFailure;

        private ProbeInput(byte[] data) {
            this.data = data;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position == failAt) {
                failAt = -1;
                throw failure;
            }
            return position == data.length ? -1 : Byte.toUnsignedInt(data[position++]);
        }

        @Override
        public void close() throws IOException {
            closeCalls++;
            if (closeFailure != null) {
                throw closeFailure;
            }
        }
    }
}
