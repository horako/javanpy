package com.horako.javanpy;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.CharBuffer;
import java.nio.ReadOnlyBufferException;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.CoderResult;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;
import java.nio.charset.UnmappableCharacterException;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStringArrayTest {
    @Test
    void numpyBytesHonorFixedPaddingOptionsAndRetainEmbeddedZeros() throws IOException {
        byte[][] expected = {new byte[0], {'A', 0, 'B'}, {(byte) 0xe8},
                "\u017elu\u0165".getBytes(StandardCharsets.UTF_8)};
        for (boolean preserve : List.of(false, true)) {
            NpyArray array = fixture("bytes_s8.npy", preserve);
            assertEquals(List.of(4L), array.shape());
            for (int i = 0; i < expected.length; i++) {
                byte[] value = preserve ? Arrays.copyOf(expected[i], 8) : expected[i];
                assertArrayEquals(value, array.getBytes(i));
                assertArrayEquals(value, array.toBytesArray()[i]);
            }
        }
        NpyArray single = fixture("bytes_s1.npy", false);
        assertArrayEquals(new byte[]{'A'}, single.getBytes(0));
        assertArrayEquals(new byte[]{(byte) 0xff}, single.getBytes(1));
        assertArrayEquals(new byte[0], single.getBytes(2));
        assertArrayEquals(new byte[]{'A', ' ', ' '},
                read("|S3", "()", new byte[]{'A', ' ', ' '}, false).getBytes());
    }

    @Test
    void numpyUnicodeHonorsEndianAndSupplementaryCharactersIndependentlyOfPaddingOptions() throws IOException {
        String[] expected = {"", "A\0B", "P\u0159\u00edli\u0161", "\ud83d\ude00", "x"};
        for (String order : List.of("le", "be")) {
            for (boolean preserve : List.of(false, true)) {
                NpyArray array = fixture("unicode_u8_" + order + ".npy", preserve);
                assertArrayEquals(expected, array.toStringArray());
                for (int i = 0; i < expected.length; i++) {
                    assertEquals(expected[i], array.getString(i));
                }
            }
        }
        assertArrayEquals(new String[]{"A", "\ud83d\ude00", ""},
                fixture("unicode_u1.npy", false).toStringArray());
    }

    @Test
    void numpyMatricesIndexLogicallyAndExportPhysicallyForEveryVersion() throws IOException {
        for (int version = 1; version <= 3; version++) {
            for (String kind : List.of("s", "u")) {
                for (boolean fortran : List.of(false, true)) {
                    for (boolean preserve : List.of(false, true)) {
                        NpyArray array = fixture("v" + version + "_" + kind + "_matrix_"
                                + (fortran ? "fortran" : "c") + ".npy", preserve);
                        assertEquals(NpyVersion.values()[version - 1], array.version());
                        assertEquals(List.of(2L, 3L), array.shape());
                        assertEquals(fortran, array.fortranOrder());
                        for (int row = 0; row < 2; row++) {
                            for (int column = 0; column < 3; column++) {
                                String expected = String.valueOf((char) ('a' + row * 3 + column));
                                if (kind.equals("s")) {
                                    assertEquals(expected + (preserve ? "\0" : ""),
                                            array.getString(StandardCharsets.US_ASCII, row, column));
                                } else {
                                    assertEquals(expected, array.getString(row, column));
                                }
                            }
                        }
                        String physical = fortran ? "adbecf" : "abcdef";
                        for (int i = 0; i < 6; i++) {
                            if (kind.equals("s")) {
                                assertArrayEquals(preserve ? new byte[]{(byte) physical.charAt(i), 0}
                                                : new byte[]{(byte) physical.charAt(i)}, array.toBytesArray()[i]);
                            } else {
                                assertEquals(String.valueOf(physical.charAt(i)), array.toStringArray()[i]);
                            }
                        }
                    }
                }
            }
        }
    }

    @Test
    void explicitCharsetsAreStrictWithPaddingRemovedBeforeDecoding() throws IOException {
        for (Charset charset : List.of(StandardCharsets.UTF_8, StandardCharsets.ISO_8859_1,
                StandardCharsets.UTF_16LE, StandardCharsets.UTF_16BE)) {
            String expected = charset.equals(StandardCharsets.ISO_8859_1) ? "\u00e8" : "\u017e\ud83d\ude00";
            byte[] encoded = expected.getBytes(charset);
            NpyArray array = read("|S" + encoded.length, "()", encoded, true);
            assertEquals(expected, array.getString(charset));
        }
        NpyArray trimmed = read("|S2", "()", new byte[]{'A', 0}, false);
        assertThrows(MalformedInputException.class, () -> trimmed.getString(StandardCharsets.UTF_16LE));
        assertEquals("A", trimmed.getString(StandardCharsets.UTF_8));
        NpyArray padded = read("|S2", "()", new byte[]{'A', 0}, true);
        assertEquals("A", padded.getString(StandardCharsets.UTF_16LE));
        assertEquals("A\0", padded.getString(StandardCharsets.UTF_8));
        assertEquals("A\0B", read("|S3", "()", new byte[]{'A', 0, 'B'}, false)
                .getString(StandardCharsets.UTF_8));
        for (byte[] invalid : List.of(new byte[]{(byte) 0xc3}, new byte[]{(byte) 0xff},
                new byte[]{(byte) 0xed, (byte) 0xa0, (byte) 0x80})) {
            NpyArray array = read("|S" + invalid.length, "()", invalid, false);
            assertThrows(MalformedInputException.class, () -> array.getString(StandardCharsets.UTF_8));
            assertArrayEquals(invalid, array.getBytes());
        }
    }

    @Test
    void charsetStateIsFreshAndUnmappableOrFlushErrorsAreReported() throws IOException {
        byte[] first = {0x1b, '$', 'B', 0x24, 0x22};
        byte[] data = Arrays.copyOf(first, 10);
        data[5] = 'A';
        NpyArray array = read("|S5", "(2,)", data, false);
        Charset charset = Charset.forName("ISO-2022-JP");
        assertEquals("\u3042", array.getString(charset, 0));
        assertEquals("A", array.getString(charset, 1));
        assertEquals("\u3042", array.getString(charset, 0));
        NpyArray scalar = read("|S1", "()", new byte[]{1}, false);
        assertThrows(UnmappableCharacterException.class, () -> scalar.getString(testCharset(1, "unmappable")));
        assertThrows(MalformedInputException.class, () -> scalar.getString(testCharset(1, "flush")));
        assertArrayEquals(new byte[]{1}, scalar.getBytes());
    }

    @Test
    void customCharsetCannotMutateOrEscapeTheElementStorage() throws IOException {
        NpyArray array = read("|S2", "(2,)", new byte[]{'A', 0, 'B', 0}, false);
        Charset charset = testCharset(1, "readonly");
        assertEquals("A", array.getString(charset, 0));
        assertEquals("B", array.getString(charset, 1));
        assertArrayEquals(new byte[]{'A'}, array.getBytes(0));
        assertArrayEquals(new byte[]{'B'}, array.getBytes(1));
    }

    @Test
    void decodedCharsetLimitIsConservativeAndDoesNotInvalidateArray() throws IOException {
        NpyArray array = read("|S1", "()", new byte[]{'A'}, false);
        IOException error = assertThrows(IOException.class,
                () -> array.getString(testCharset(Float.MAX_VALUE, "copy")));
        assertTrue(error.getMessage().contains("UTF-16"));
        assertEquals("A", array.getString(StandardCharsets.US_ASCII));
    }

    @Test
    void exportsAndIndividualByteValuesAreDefensiveIncludingEmptyValues() throws IOException {
        NpyArray bytes = read("|S2", "(2,)", new byte[]{'A', 0, 'B', 0}, false);
        byte[][] first = bytes.toBytesArray();
        byte[][] second = bytes.toBytesArray();
        assertNotSame(first, second);
        assertNotSame(first[0], second[0]);
        first[0][0] = 'X';
        first[1] = new byte[]{'Y'};
        bytes.getBytes(0)[0] = 'Z';
        assertArrayEquals(new byte[]{'A'}, bytes.getBytes(0));
        assertArrayEquals(new byte[]{'B'}, bytes.getBytes(1));
        assertArrayEquals(new byte[]{'A'}, second[0]);
        NpyArray zero = read("|S0", "(2,)", new byte[0], false);
        byte[][] empty = zero.toBytesArray();
        assertNotSame(empty[0], empty[1]);
        assertNotSame(empty[0], zero.getBytes(0));
        NpyArray unicode = fixture("unicode_u1.npy", false);
        String[] strings = unicode.toStringArray();
        strings[0] = "changed";
        assertEquals("A", unicode.getString(0));
        assertNotSame(strings, unicode.toStringArray());
    }

    @Test
    void zeroWidthFixturesScalarsAndArraysDoNotReadPayload() throws IOException {
        assertEquals(3, fixture("bytes_s0.npy", false).toBytesArray().length);
        assertArrayEquals(new String[]{"", "", ""}, fixture("unicode_u0.npy", false).toStringArray());
        for (String descriptor : List.of("S0", "|S0", "<S0", ">S0", "=S0",
                "U0", "|U0", "<U0", ">U0", "=U0")) {
            for (String shape : List.of("()", "(3,)", "(2, 3)")) {
                ProbeInput input = new ProbeInput(npy(descriptor, shape, new byte[]{99}));
                NpyArray array = NpyReader.read(input);
                assertEquals(input.data.length - 1, input.position);
                assertEquals(input.data.length - 1, input.calls);
                long[] indices = new long[array.rank()];
                if (descriptor.contains("S")) {
                    assertArrayEquals(new byte[0], array.getBytes(indices));
                    assertEquals("", array.getString(StandardCharsets.UTF_8, indices));
                } else {
                    assertEquals("", array.getString(indices));
                }
                assertEquals(99, input.read());
            }
        }
    }

    @Test
    void nonzeroWidthScalarsAndEmptyHugeDescriptorsAreSupported() throws IOException {
        assertArrayEquals(new byte[]{'A'}, read("|S2", "()", new byte[]{'A', 0}, false).getBytes());
        assertEquals("\ud83d\ude00", read(">U2", "()", unicode(">", 0x1f600, 0), false).getString());
        for (String descriptor : List.of("|S9223372036854775807", "<U2305843009213693951")) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(9223372036854775807, 2, 0)", new byte[]{99}));
            NpyArray array = NpyReader.read(input);
            assertEquals(0, array.elementCount());
            if (descriptor.contains("S")) {
                assertEquals(0, array.toBytesArray().length);
                assertThrows(IndexOutOfBoundsException.class, () -> array.getBytes(0, 0, 0));
            } else {
                assertEquals(0, array.toStringArray().length);
                assertThrows(IndexOutOfBoundsException.class, () -> array.getString(0, 0, 0));
            }
            assertEquals(input.data.length - 1, input.position);
            assertEquals(99, input.read());
        }
    }

    @Test
    void unicodeNativeOrderScalarBoundariesAndZerosMatchStreaming() throws IOException {
        int[] points = {0, 'A', 0, 0xd7ff, 0xe000, 0xfeff, 0xffff, 0x10000, 0x10ffff, 0, 0};
        String expected = new String(points, 0, points.length - 2);
        for (String marker : List.of("<", ">", "=", "")) {
            assertEquals(expected, read(marker + "U" + points.length, "()",
                    unicode(marker, points), false).getString());
        }
    }

    @Test
    void malformedUnicodeStopsAtTheFailingElementWithoutReturningAnArray() throws IOException {
        for (String marker : List.of("<", ">", "=", "")) {
            for (int invalid : new int[]{0xd800, 0xdbff, 0xdc00, 0xdfff, 0x110000, 0x80000000, -1}) {
                byte[] payload = unicode(marker, 'A', 0, invalid, 0, 'Z', 0);
                ProbeInput input = new ProbeInput(npy(marker + "U2", "(3,)", payload));
                IOException error = assertThrows(IOException.class, () -> NpyReader.read(input));
                assertTrue(error.getMessage().contains("Invalid Unicode scalar"));
                assertEquals(input.data.length - 8, input.position);
                assertEquals(0, input.closeCalls);
            }
        }
        assertThrows(IOException.class, () -> read("<U2", "()", unicode("<", 0xd83d, 0xde00), false));
    }

    @Test
    void stringAccessorsRejectWrongDtypesBeforeCharsetOrIndices() throws IOException {
        NpyArray bytes = read("|S1", "()", new byte[]{'A'}, false);
        NpyArray unicode = read("<U1", "()", unicode("<", 'A'), false);
        NpyArray numeric = read("|i1", "()", new byte[]{1}, false);
        for (NpyArray array : List.of(bytes, unicode)) {
            assertThrows(IllegalArgumentException.class, array::getLong);
            assertThrows(IllegalArgumentException.class, array::toLongArray);
        }
        assertThrows(IllegalArgumentException.class, bytes::getString);
        assertThrows(IllegalArgumentException.class, bytes::toStringArray);
        assertThrows(IllegalArgumentException.class, unicode::getBytes);
        assertThrows(IllegalArgumentException.class, unicode::toBytesArray);
        assertThrows(IllegalArgumentException.class, () -> unicode.getString((Charset) null));
        assertThrows(IllegalArgumentException.class, () -> numeric.getString((Charset) null));
        assertThrows(IllegalArgumentException.class, numeric::getString);
        assertThrows(IllegalArgumentException.class, numeric::getBytes);
        assertThrows(IllegalArgumentException.class, numeric::toBytesArray);
        assertThrows(IllegalArgumentException.class, numeric::toStringArray);
        assertThrows(NullPointerException.class, () -> bytes.getString((Charset) null));
        assertThrows(NullPointerException.class, () -> bytes.getBytes((long[]) null));
        assertThrows(NullPointerException.class, () -> unicode.getString((long[]) null));
        assertThrows(IllegalArgumentException.class, () -> bytes.getBytes(0));
        assertThrows(IllegalArgumentException.class, () -> unicode.getString(0));
        NpyArray vector = fixture("unicode_u1.npy", false);
        assertThrows(IndexOutOfBoundsException.class, () -> vector.getString(-1));
        assertThrows(IndexOutOfBoundsException.class, () -> vector.getString(3));
    }

    @Test
    void stringAllocationBoundariesIncludeStorageReferencesObjectsAndWorkspace() throws IOException {
        long budget = 256L * 1024 * 1024;
        NpyReadOptions options = new NpyReadOptions(false, budget);
        for (int rank : List.of(0, 1, 7)) {
            long available = budget - rank * 8L - 64;
            for (int width : List.of(1, 4, 1024, 16 * 1024 * 1024)) {
                NpyDType bytes = NpyDType.parse("|S" + width);
                long maximum = available / width;
                assertEquals(maximum, NpyArray.checkedLength(bytes, maximum, rank, options));
                assertThrows(IOException.class, () -> NpyArray.checkedLength(bytes, maximum + 1, rank, options));
            }
            for (int slots : List.of(0, 1, 1024, 4 * 1024 * 1024)) {
                NpyDType unicode = NpyDType.parse("<U" + slots);
                long width = slots * 4L;
                long maximum = (available - 4 * width - 16 * 1024 - 256) / (104 + width);
                assertEquals(maximum, NpyArray.checkedLength(unicode, maximum, rank, options));
                assertThrows(IOException.class, () -> NpyArray.checkedLength(unicode, maximum + 1, rank, options));
            }
        }
        assertEquals(Integer.MAX_VALUE, NpyArray.checkedLength(NpyDType.parse("|S0"), Integer.MAX_VALUE, 1));
        for (String descriptor : List.of("|S0", "|U0")) {
            NpyDType dtype = NpyDType.parse(descriptor);
            assertThrows(IOException.class, () -> NpyArray.checkedLength(dtype, 1L + Integer.MAX_VALUE, 0));
        }
    }

    @Test
    void rejectsEagerAndPerElementLimitsBeforePayloadConsumption() throws IOException {
        for (String descriptor : List.of("|S16777217", "<U4194305")) {
            assertRejected(descriptor, "(1,)");
            assertEquals(0, NpyArray.checkedLength(NpyDType.parse(descriptor), 0, 1));
            assertThrows(IOException.class, () -> NpyArray.checkedLength(NpyDType.parse(descriptor), 1, 1));
        }
        assertRejected("|S1", "(268435456,)");
        assertRejected("<U1", "(2500000,)");
        assertRejected("<U0", "(3000000,)");
        assertRejected("|S0", "(2147483648,)");
        assertRejected("<U2", "(1152921504606846976,)");
        assertRejected("|S1", "(9223372036854775807, 2)");
        assertThrows(IOException.class, () -> NpyArray.checkedLength(NpyDType.parse("<U0"), 0, Integer.MAX_VALUE,
                new NpyReadOptions(false, 256L * 1024 * 1024)));
    }

    @Test
    void originalTransientIoFailuresAndTruncationStopEveryStringLoadImmediately() throws IOException {
        for (String descriptor : List.of("|S2", "<U2", ">U2")) {
            int width = Math.toIntExact(NpyDType.parse(descriptor).itemWidthBytes());
            byte[] data = npy(descriptor, "(2,)", new byte[width * 2 + 1]);
            int headerLength = data.length - width * 2 - 1;
            for (int offset = 0; offset < width * 2; offset++) {
                for (boolean owned : List.of(false, true)) {
                    ProbeInput input = new ProbeInput(data);
                    int failAt = headerLength + offset;
                    input.failAt = failAt;
                    assertSame(input.failure, assertThrows(IOException.class, () -> {
                        if (owned) {
                            NpyReader.read(TrackingPath.forInput(input));
                        } else {
                            NpyReader.read(input);
                        }
                    }));
                    assertEquals(failAt, input.position);
                    assertEquals(failAt + 1, input.calls);
                    assertEquals(owned ? 1 : 0, input.closeCalls);
                }
                ProbeInput truncated = new ProbeInput(Arrays.copyOf(data, headerLength + offset));
                assertThrows(EOFException.class, () -> NpyReader.read(truncated));
                assertEquals(0, truncated.closeCalls);
            }
        }
    }

    @Test
    void pathCleanupPreservesIdenticalAndDistinctStringReadFailures() throws IOException {
        for (String descriptor : List.of("|S4", "<U1")) {
            byte[] data = npy(descriptor, "(2,)", new byte[9]);
            int headerLength = data.length - 9;
            for (int failAt : List.of(headerLength - 1, headerLength + 6)) {
                for (boolean same : List.of(false, true)) {
                    ProbeInput input = new ProbeInput(data);
                    input.failAt = failAt;
                    input.closeFailure = same ? input.failure : new IOException("close failed");
                    assertSame(input.failure, assertThrows(IOException.class,
                            () -> NpyReader.read(TrackingPath.forInput(input))));
                    assertArrayEquals(same ? new Throwable[0] : new Throwable[]{input.closeFailure},
                            input.failure.getSuppressed());
                    assertEquals(1, input.closeCalls);
                    assertEquals(failAt, input.position);
                    assertEquals(failAt + 1, input.calls);
                }
            }
        }
    }

    @Test
    void exactPayloadBoundariesAndOwnershipArePreservedOnSuccessAndMalformedValues() throws IOException {
        for (String descriptor : List.of("|S2", "<U1")) {
            int width = Math.toIntExact(NpyDType.parse(descriptor).itemWidthBytes());
            byte[] data = npy(descriptor, "(2,)", new byte[width * 2 + 1]);
            for (boolean owned : List.of(false, true)) {
                ProbeInput input = new ProbeInput(data);
                if (owned) {
                    NpyReader.read(TrackingPath.forInput(input), new NpyReadOptions(true));
                } else {
                    NpyReader.read(input, new NpyReadOptions(true));
                }
                assertEquals(data.length - 1, input.position);
                assertEquals(data.length - 1, input.calls);
                assertEquals(owned ? 1 : 0, input.closeCalls);
            }
        }
        ProbeInput malformed = new ProbeInput(npy("<U1", "(2,)", unicode("<", 0xd800, 'Z')));
        assertThrows(IOException.class, () -> NpyReader.read(TrackingPath.forInput(malformed)));
        assertEquals(1, malformed.closeCalls);
        assertEquals(malformed.data.length - 4, malformed.position);
    }

    @Test
    void flatByteDecoderFailurePermanentlyInvalidatesWithoutFurtherReads() {
        ProbeInput input = new ProbeInput(new byte[]{1, 2, 3, 4});
        input.failAt = 1;
        NpyValueDecoder decoder = new NpyValueDecoder(input, NpyDType.parse("|S2"), 2);
        byte[] target = new byte[6];
        assertSame(input.failure, assertThrows(IOException.class, () -> decoder.readBytesInto(target, 2)));
        int calls = input.calls;
        assertEquals(1, target[2]);
        assertSame(input.failure,
                assertThrows(IllegalStateException.class, () -> decoder.readBytesInto(target, 2)).getCause());
        assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::readBytes).getCause());
        assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::hasNext).getCause());
        assertEquals(calls, input.calls);
    }

    private static void assertRejected(String descriptor, String shape) throws IOException {
        ProbeInput input = new ProbeInput(npy(descriptor, shape, new byte[]{99}));
        IOException error = assertThrows(IOException.class,
                () -> NpyReader.read(input, new NpyReadOptions(false, 256L * 1024 * 1024)));
        assertNotNull(error.getMessage());
        assertEquals(input.data.length - 1, input.position);
        assertEquals(0, input.closeCalls);
        assertEquals(99, input.read());
    }

    private static NpyArray fixture(String name, boolean preserve) throws IOException {
        try (InputStream input = NpyStringArrayTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-values/" + name)) {
            assertNotNull(input, name);
            return NpyReader.read(input, new NpyReadOptions(preserve));
        }
    }

    private static NpyArray read(String descriptor, String shape, byte[] payload, boolean preserve) throws IOException {
        return NpyReader.read(new ByteArrayInputStream(npy(descriptor, shape, payload)),
                new NpyReadOptions(preserve));
    }

    private static byte[] npy(String descriptor, String shape, byte[] payload) throws IOException {
        byte[] header = ("{'descr': '" + descriptor + "', 'fortran_order': False, 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.US_ASCII);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                (byte) header.length, (byte) (header.length >>> 8)});
        output.write(header);
        output.write(payload);
        return output.toByteArray();
    }

    private static byte[] unicode(String marker, int... points) {
        ByteOrder order = marker.equals("<") ? ByteOrder.LITTLE_ENDIAN
                : marker.equals(">") ? ByteOrder.BIG_ENDIAN : ByteOrder.nativeOrder();
        ByteBuffer bytes = ByteBuffer.allocate(points.length * 4).order(order);
        for (int point : points) {
            bytes.putInt(point);
        }
        return bytes.array();
    }

    private static Charset testCharset(float expansion, String behavior) {
        return new Charset("test-" + behavior, null) {
            @Override public boolean contains(Charset charset) { return false; }
            @Override public CharsetEncoder newEncoder() { throw new UnsupportedOperationException(); }
            @Override public CharsetDecoder newDecoder() {
                return new CharsetDecoder(this, 1, expansion) {
                    @Override protected CoderResult decodeLoop(ByteBuffer input, CharBuffer output) {
                        if (behavior.equals("unmappable") && input.hasRemaining()) {
                            return CoderResult.unmappableForLength(1);
                        }
                        if (behavior.equals("readonly") && input.hasRemaining()) {
                            assertEquals(1, input.capacity());
                            assertThrows(ReadOnlyBufferException.class, () -> input.put(0, (byte) 'X'));
                            assertFalse(input.hasArray());
                        }
                        while (input.hasRemaining()) {
                            if (!output.hasRemaining()) {
                                return CoderResult.OVERFLOW;
                            }
                            output.put((char) Byte.toUnsignedInt(input.get()));
                        }
                        return CoderResult.UNDERFLOW;
                    }
                    @Override protected CoderResult implFlush(CharBuffer output) {
                        return behavior.equals("flush") ? CoderResult.malformedForLength(1) : CoderResult.UNDERFLOW;
                    }
                };
            }
        };
    }

    private static final class ProbeInput extends InputStream {
        private final byte[] data;
        private final IOException failure = new IOException("transient read failure");
        private int failAt = -1;
        private int position;
        private int calls;
        private int closeCalls;
        private IOException closeFailure;

        private ProbeInput(byte[] data) { this.data = data; }

        @Override public int read() throws IOException {
            calls++;
            if (position == failAt) {
                failAt = -1;
                throw failure;
            }
            return position == data.length ? -1 : Byte.toUnsignedInt(data[position++]);
        }

        @Override public void close() throws IOException {
            closeCalls++;
            if (closeFailure != null) {
                throw closeFailure;
            }
        }
    }
}
