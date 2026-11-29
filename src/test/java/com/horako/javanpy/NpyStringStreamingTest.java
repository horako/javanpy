package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.CharBuffer;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.CoderResult;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;
import java.nio.charset.UnmappableCharacterException;
import java.util.Arrays;
import java.util.List;
import java.util.NoSuchElementException;

import static org.junit.jupiter.api.Assertions.*;

class NpyStringStreamingTest {
    @Test
    void numpyByteFixturesRespectPaddingAndReturnIndependentArrays() throws IOException {
        byte[][] expected = {new byte[0], {'A', 0, 'B'}, {(byte) 0xe8},
                "\u017elu\u0165".getBytes(StandardCharsets.UTF_8)};
        for (boolean preserve : List.of(false, true)) {
            try (NpyReader reader = NpyReader.open(fixture("bytes_s8.npy"), new NpyReadOptions(preserve))) {
                for (byte[] bytes : expected) {
                    assertTrue(reader.hasNext());
                    byte[] actual = reader.readBytes();
                    assertArrayEquals(preserve ? Arrays.copyOf(bytes, 8) : bytes, actual);
                    Arrays.fill(actual, (byte) 99);
                }
                assertFalse(reader.hasNext());
            }
        }
        try (NpyReader reader = NpyReader.open(fixture("bytes_s1.npy"))) {
            assertArrayEquals(new byte[]{'A'}, reader.readBytes());
            assertArrayEquals(new byte[]{(byte) 0xff}, reader.readBytes());
            assertArrayEquals(new byte[0], reader.readBytes());
            assertFalse(reader.hasNext());
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                npy("|S3", "(1,)", new byte[]{'A', ' ', ' '})))) {
            assertArrayEquals(new byte[]{'A', ' ', ' '}, reader.readBytes());
        }
    }

    @Test
    void numpyUnicodeFixturesDecodeBothOrdersAndIgnorePaddingOption() throws IOException {
        for (String order : List.of("le", "be")) {
            for (boolean preserve : List.of(false, true)) {
                try (NpyReader reader = NpyReader.open(fixture("unicode_u8_" + order + ".npy"),
                        new NpyReadOptions(preserve))) {
                    for (String expected : List.of("", "A\0B", "P\u0159\u00edli\u0161", "\ud83d\ude00", "x")) {
                        assertEquals(expected, reader.readString());
                    }
                    assertFalse(reader.hasNext());
                }
            }
        }
        try (NpyReader reader = NpyReader.open(fixture("unicode_u1.npy"))) {
            assertEquals("A", reader.readString());
            assertEquals("\ud83d\ude00", reader.readString());
            assertEquals("", reader.readString());
        }
    }

    @Test
    void numpyMatricesStreamInPhysicalOrderForEveryVersion() throws IOException {
        for (int version = 1; version <= 3; version++) {
            for (String kind : List.of("s", "u")) {
                for (String order : List.of("c", "fortran")) {
                    try (NpyReader reader = NpyReader.open(fixture(
                            "v" + version + "_" + kind + "_matrix_" + order + ".npy"))) {
                        assertEquals(NpyVersion.values()[version - 1], reader.version());
                        assertEquals(order.equals("fortran"), reader.header().fortranOrder());
                        for (char expected : (order.equals("c") ? "abcdef" : "adbecf").toCharArray()) {
                            assertEquals(String.valueOf(expected), kind.equals("s")
                                    ? reader.readString(StandardCharsets.US_ASCII) : reader.readString());
                        }
                        assertFalse(reader.hasNext());
                    }
                }
            }
        }
    }

    @Test
    void explicitCharsetsAreStrictAndPaddingIsRemovedBeforeDecoding() throws IOException {
        for (Charset charset : List.of(StandardCharsets.UTF_8, StandardCharsets.ISO_8859_1,
                StandardCharsets.UTF_16LE, StandardCharsets.UTF_16BE)) {
            String expected = charset.equals(StandardCharsets.ISO_8859_1) ? "\u00e8" : "\u017e\ud83d\ude00";
            byte[] encoded = expected.getBytes(charset);
            try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                    npy("|S" + encoded.length, "(1,)", encoded)), new NpyReadOptions(true))) {
                assertEquals(expected, reader.readString(charset));
            }
        }
        byte[] data = npy("|S2", "(1,)", new byte[]{'A', 0});
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(data))) {
            IOException failure = assertThrows(MalformedInputException.class,
                    () -> reader.readString(StandardCharsets.UTF_16LE));
            assertSame(failure, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(data), new NpyReadOptions(true))) {
            assertEquals("A", reader.readString(StandardCharsets.UTF_16LE));
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(data), new NpyReadOptions(true))) {
            assertEquals("A\0", reader.readString(StandardCharsets.UTF_8));
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                npy("|S3", "(1,)", new byte[]{'A', 0, 'B'})))) {
            assertEquals("A\0B", reader.readString(StandardCharsets.UTF_8));
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                npy("|S1", "(1,)", new byte[]{1})))) {
            assertThrows(UnmappableCharacterException.class, () -> reader.readString(testCharset(1)));
            assertThrows(IllegalStateException.class, reader::readBytes);
        }
    }

    @Test
    void charsetStateCannotCarryAcrossElementsAndIncompleteFinalSequencesFail() throws IOException {
        for (byte[] invalid : List.of(new byte[]{(byte) 0xc3}, new byte[]{(byte) 0xff},
                new byte[]{(byte) 0xed, (byte) 0xa0, (byte) 0x80})) {
            ProbeInput input = new ProbeInput(npy("|S" + invalid.length, "(2,)",
                    concat(invalid, new byte[invalid.length])));
            try (NpyReader reader = NpyReader.open(input)) {
                int start = input.position;
                IOException failure = assertThrows(MalformedInputException.class,
                        () -> reader.readString(StandardCharsets.UTF_8));
                assertEquals(start + invalid.length, input.position);
                assertFailed(reader, input, failure);
            }
        }
        Charset stateful = Charset.forName("ISO-2022-JP");
        // JIS X 0208 for U+3042, intentionally without an escape back to ASCII.
        byte[] first = {0x1b, '$', 'B', 0x24, 0x22};
        byte[] second = Arrays.copyOf(new byte[]{'A'}, first.length);
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                npy("|S" + first.length, "(2,)", concat(first, second))))) {
            assertEquals("\u3042", reader.readString(stateful));
            assertEquals("A", reader.readString(stateful));
        }
        ProbeInput input = new ProbeInput(npy("|S1", "(2,)", new byte[]{'A', (byte) 0xff}));
        try (NpyReader reader = NpyReader.open(input)) {
            assertEquals("A", reader.readString(StandardCharsets.UTF_8));
            IOException failure = assertThrows(MalformedInputException.class,
                    () -> reader.readString(StandardCharsets.UTF_8));
            assertFailed(reader, input, failure);
        }
    }

    @Test
    void unicodeScalarBoundariesNativeOrderBomAndZeros() throws IOException {
        int[] points = {0, 0x41, 0, 0xd7ff, 0xe000, 0xfeff, 0xffff, 0x10000, 0x10ffff, 0, 0};
        String expected = new String(points, 0, points.length - 2);
        for (String marker : List.of("<", ">", "=", "")) {
            try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                    npy(marker + "U" + points.length, "()", unicode(marker, points))))) {
                assertEquals(expected, reader.readString(), marker);
                assertFalse(reader.hasNext());
            }
            try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                    npy(marker + "U1", "()", unicode(marker, 0))))) {
                assertEquals("", reader.readString());
            }
        }
    }

    @Test
    void invalidUnicodePermanentlyFailsEvenAfterSuccessfulElement() throws IOException {
        for (String marker : List.of("<", ">", "=", "")) {
            for (int invalid : new int[]{0xd800, 0xdbff, 0xdc00, 0xdfff, 0x110000, 0x80000000, -1}) {
                ProbeInput input = new ProbeInput(npy(marker + "U2", "(2,)",
                        unicode(marker, 'A', 0, 0, invalid)));
                NpyReader reader = NpyReader.open(input);
                assertEquals("A", reader.readString());
                IOException failure = assertThrows(IOException.class, reader::readString);
                assertTrue(failure.getMessage().contains("slot 1"));
                assertTrue(failure.getMessage().contains(Integer.toHexString(invalid)));
                assertFailed(reader, input, failure);
                reader.close();
                assertFailed(reader, input, failure);
                assertEquals(marker + "U2", reader.dtype().descriptor());
                assertEquals(List.of(2L), reader.header().shape());
                assertEquals(NpyVersion.V1_0, reader.version());
                assertFalse(input.closed);
            }
        }
        try (NpyReader reader = NpyReader.open(new ByteArrayInputStream(
                npy("<U2", "(1,)", unicode("<", 0xd83d, 0xde00))))) {
            assertThrows(IOException.class, reader::readString);
        }
    }

    @Test
    void zeroWidthReadsCountElementsWithoutTouchingPayload() throws IOException {
        for (String descriptor : List.of("S0", "|S0", "<S0", ">S0", "=S0",
                "U0", "|U0", "<U0", ">U0", "=U0")) {
            for (boolean preserve : List.of(false, true)) {
                ProbeInput input = new ProbeInput(npy(descriptor, "(3,)", new byte[]{99}));
                try (NpyReader reader = NpyReader.open(input, new NpyReadOptions(preserve))) {
                    int calls = input.calls;
                    for (int i = 0; i < 3; i++) {
                        assertTrue(reader.hasNext());
                        if (descriptor.contains("S")) {
                            if (i == 1) {
                                assertEquals("", reader.readString(StandardCharsets.UTF_8));
                            } else {
                                assertArrayEquals(new byte[0], reader.readBytes());
                            }
                        } else {
                            assertEquals("", reader.readString());
                        }
                    }
                    assertFalse(reader.hasNext());
                    assertEquals(calls, input.calls);
                    assertThrows(NoSuchElementException.class, () -> readCompatible(reader));
                }
                assertEquals(99, input.read());
            }
        }
        for (String fixture : List.of("bytes_s0.npy", "unicode_u0.npy")) {
            try (NpyReader reader = NpyReader.open(fixture(fixture))) {
                assertEquals(0, reader.dtype().itemWidthBytes());
                for (int i = 0; i < 3; i++) {
                    readCompatible(reader);
                }
                assertFalse(reader.hasNext());
            }
        }
        for (String descriptor : List.of("|S0", "|U0")) {
            try (NpyReader scalar = NpyReader.open(new ByteArrayInputStream(npy(descriptor, "()", new byte[0])))) {
                readCompatible(scalar);
                assertFalse(scalar.hasNext());
            }
            try (NpyReader huge = NpyReader.open(new ByteArrayInputStream(
                    npy(descriptor, "(9223372036854775807,)", new byte[0])))) {
                readCompatible(huge);
                assertTrue(huge.hasNext());
            }
        }
    }

    @Test
    void allocationLimitsAreCheckedWithoutAllocatingStringStorage() throws IOException {
        int limit = NpyStringDecoder.MAX_STRING_BYTES;
        assertEquals(16 * 1024 * 1024, limit);
        for (String descriptor : List.of("|S" + limit, "<U" + limit / 4)) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(1,)", new byte[]{99}));
            try (NpyReader reader = NpyReader.open(input)) {
                assertTrue(reader.hasNext());
                assertEquals(99, input.read());
            }
        }
        for (String descriptor : List.of("|S" + (limit + 1), "<U" + (limit / 4 + 1),
                "|S9223372036854775807", "<U2305843009213693951")) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(1,)", new byte[]{99}));
            IOException failure = assertThrows(IOException.class, () -> NpyReader.open(input));
            assertTrue(failure.getMessage().contains("limit"));
            assertEquals(99, input.read());
            assertFalse(input.closed);
            for (String shape : List.of("(0,)", "(9223372036854775807, 2, 0)")) {
                ProbeInput empty = new ProbeInput(npy(descriptor, shape, new byte[]{99}));
                try (NpyReader reader = NpyReader.open(empty)) {
                    assertFalse(reader.hasNext());
                    assertThrows(NoSuchElementException.class, () -> readCompatible(reader));
                    assertEquals(99, empty.read());
                }
            }
        }
        assertEquals(NpyStringDecoder.MAX_STRING_CHARS,
                NpyStringDecoder.checkedStringLength(NpyStringDecoder.MAX_STRING_CHARS));
        for (double size : new double[]{NpyStringDecoder.MAX_STRING_CHARS + 1d, Double.MAX_VALUE,
                Double.POSITIVE_INFINITY, Double.NaN, -1}) {
            assertThrows(IOException.class, () -> NpyStringDecoder.checkedStringLength(size));
        }
        ProbeInput input = new ProbeInput(npy("|S2", "(1,)", new byte[]{1, 2}));
        try (NpyReader reader = NpyReader.open(input)) {
            int position = input.position;
            IOException failure = assertThrows(IOException.class,
                    () -> reader.readString(testCharset(NpyStringDecoder.MAX_STRING_CHARS)));
            assertEquals(position, input.position);
            assertFailed(reader, input, failure);
        }
        for (String descriptor : List.of("|S2", "<U1")) {
            ProbeInput overflow = new ProbeInput(npy(descriptor, "(9223372036854775807,)", new byte[]{99}));
            assertThrows(IOException.class, () -> NpyReader.open(overflow));
            assertEquals(99, overflow.read());
        }
    }

    @Test
    void mismatchesNullCharsetAndExhaustionNeverConsumeInput() throws IOException {
        List<String> descriptors = List.of("|i1", "<u8", "<f4", ">f8", "|b1", "|S1", "<U1");
        for (String descriptor : descriptors) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(1,)",
                    new byte[Math.toIntExact(NpyDType.parse(descriptor).itemWidthBytes())]));
            try (NpyReader reader = NpyReader.open(input)) {
                int calls = input.calls;
                boolean bytes = descriptor.equals("|S1");
                boolean unicode = descriptor.equals("<U1");
                if (!bytes) {
                    assertThrows(IllegalArgumentException.class, reader::readBytes);
                    assertThrows(IllegalArgumentException.class, () -> reader.readString(StandardCharsets.UTF_8));
                    assertThrows(IllegalArgumentException.class, () -> reader.readString(null));
                } else {
                    assertThrows(NullPointerException.class, () -> reader.readString(null));
                }
                if (!unicode) {
                    assertThrows(IllegalArgumentException.class, reader::readString);
                }
                if (bytes || unicode) {
                    for (ReadAction action : List.<ReadAction>of(NpyReader::readLong, NpyReader::readUnsignedLong,
                            NpyReader::readFloat, NpyReader::readDouble, NpyReader::readBoolean)) {
                        assertThrows(IllegalArgumentException.class, () -> action.read(reader));
                    }
                    assertEquals(calls, input.calls);
                    readCompatible(reader);
                    calls = input.calls;
                    assertThrows(NoSuchElementException.class, () -> readCompatible(reader));
                    if (bytes) {
                        assertThrows(NoSuchElementException.class, () -> reader.readString(StandardCharsets.UTF_8));
                        assertThrows(NullPointerException.class, () -> reader.readString(null));
                        assertThrows(IllegalArgumentException.class, reader::readString);
                    } else {
                        assertThrows(IllegalArgumentException.class, reader::readBytes);
                        assertThrows(IllegalArgumentException.class, () -> reader.readString(null));
                    }
                }
                assertEquals(calls, input.calls);
            }
        }
    }

    @Test
    void exhaustedNumericAndBooleanReadersRejectStringAccessorsBeforeArgumentsOrExhaustion() throws IOException {
        for (String descriptor : List.of("|i1", "<i2", ">i4", "=i8", "|u1", "<u2", ">u4", "=u8",
                "<f4", ">f8", "|b1")) {
            NpyDType dtype = NpyDType.parse(descriptor);
            ProbeInput input = new ProbeInput(npy(descriptor, "(1,)",
                    concat(new byte[Math.toIntExact(dtype.itemWidthBytes())], new byte[]{99})));
            try (NpyReader reader = NpyReader.open(input)) {
                ReadAction compatible = switch (dtype.kind()) {
                    case SIGNED_INTEGER -> NpyReader::readLong;
                    case UNSIGNED_INTEGER -> dtype.itemWidthBytes() == Long.BYTES
                            ? NpyReader::readUnsignedLong : NpyReader::readLong;
                    case FLOAT -> dtype.itemWidthBytes() == Float.BYTES
                            ? NpyReader::readFloat : NpyReader::readDouble;
                    case BOOLEAN -> NpyReader::readBoolean;
                    default -> throw new AssertionError(descriptor);
                };
                compatible.read(reader);
                int calls = input.calls;
                int position = input.position;
                for (int repeat = 0; repeat < 2; repeat++) {
                    assertFalse(reader.hasNext());
                    assertThrows(IllegalArgumentException.class, reader::readBytes, descriptor);
                    assertThrows(IllegalArgumentException.class, reader::readString, descriptor);
                    assertThrows(IllegalArgumentException.class,
                            () -> reader.readString(StandardCharsets.UTF_8), descriptor);
                    assertThrows(IllegalArgumentException.class, () -> reader.readString(null), descriptor);
                    assertThrows(NoSuchElementException.class, () -> compatible.read(reader), descriptor);
                    assertFalse(reader.hasNext());
                    assertEquals(calls, input.calls, descriptor);
                    assertEquals(position, input.position, descriptor);
                    assertEquals(dtype, reader.dtype());
                }
                assertEquals(99, input.read());
            }
        }
    }

    @Test
    void shortReadsZeroBulkReadsAndChunkBoundariesPreserveExactPayloadBoundary() throws IOException {
        byte[] unicode = unicode(">", ("A\0\ud83d\ude00".repeat(900) + "Z\0").codePoints().toArray());
        for (String descriptor : List.of("|S" + unicode.length, ">U" + unicode.length / 4)) {
            for (int chunk : List.of(1, 3, 7, 8191, Integer.MAX_VALUE)) {
                for (boolean zeroReads : List.of(false, true)) {
                    ProbeInput input = new ProbeInput(npy(descriptor, "(1,)", concat(unicode, new byte[]{99})));
                    input.chunk = chunk;
                    input.zeroReads = zeroReads;
                    try (NpyReader reader = NpyReader.open(input, new NpyReadOptions(true))) {
                        input.payloadEnd = input.position + unicode.length;
                        if (descriptor.contains("S")) {
                            assertArrayEquals(unicode, reader.readBytes());
                        } else {
                            assertEquals("A\0\ud83d\ude00".repeat(900) + "Z", reader.readString());
                        }
                        int calls = input.calls;
                        assertFalse(reader.hasNext());
                        assertThrows(NoSuchElementException.class, () -> readCompatible(reader));
                        assertEquals(calls, input.calls);
                        assertEquals(99, input.read());
                    }
                    assertFalse(input.closed);
                }
            }
        }
    }

    @Test
    void truncationAndIoFailuresAtEveryBytePermanentlyFailAllStringAccessors() throws IOException {
        for (String descriptor : List.of("|S8", "<U2")) {
            for (boolean charset : List.of(false, true)) {
                if (charset && descriptor.contains("U")) {
                    continue;
                }
                ReadAction action = charset ? reader -> reader.readString(StandardCharsets.UTF_8)
                        : NpyStringStreamingTest::readCompatible;
                for (int offset = 0; offset < 8; offset++) {
                    ProbeInput truncated = new ProbeInput(npy(descriptor, "(2,)", new byte[8 + offset]));
                    try (NpyReader reader = NpyReader.open(truncated)) {
                        action.read(reader);
                        IOException failure = assertThrows(EOFException.class, () -> action.read(reader));
                        assertTrue(failure.getMessage().contains("received " + offset));
                        assertFailed(reader, truncated, failure);
                    }
                    ProbeInput broken = new ProbeInput(npy(descriptor, "(2,)", new byte[16]));
                    NpyReader reader = NpyReader.open(broken);
                    action.read(reader);
                    broken.failAt = broken.position + offset;
                    IOException failure = assertThrows(IOException.class, () -> action.read(reader));
                    assertSame(broken.failure, failure);
                    assertFailed(reader, broken, failure);
                    reader.close();
                    assertFailed(reader, broken, failure);
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void transientFailuresPermanentlyFailByteReads(int completedElements) throws IOException {
        assertTransientFailure("|S8", "ABCDEFGH".getBytes(StandardCharsets.US_ASCII),
                NpyReader::readBytes, completedElements);
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void transientFailuresPermanentlyFailCharsetReads(int completedElements) throws IOException {
        assertTransientFailure("|S8", "ABCDEFGH".getBytes(StandardCharsets.US_ASCII),
                reader -> reader.readString(StandardCharsets.UTF_8), completedElements);
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void transientFailuresPermanentlyFailUnicodeReads(int completedElements) throws IOException {
        for (String marker : List.of("<", ">")) {
            assertTransientFailure(marker + "U2", unicode(marker, 'A', 0x1f600),
                    NpyReader::readString, completedElements);
        }
    }

    @Test
    void unicodeTruncationInSecondChunkReportsWholeElementAndPermanentlyFails() throws IOException {
        ProbeInput input = new ProbeInput(npy("<U2050", "(1,)", new byte[8193]));
        NpyReader reader = NpyReader.open(input);
        EOFException failure = assertThrows(EOFException.class, reader::readString);
        assertEquals("Truncated NPY payload: expected 8200 bytes for an element, received 8193",
                failure.getMessage());
        assertFailed(reader, input, failure);
        int calls = input.calls;
        reader.close();
        assertFailed(reader, input, failure);
        assertEquals(calls, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void unicodeTransientFailureInSecondChunkRetainsIdentityAndPermanentlyFails() throws IOException {
        TransientFailureInput input = new TransientFailureInput(npy("<U2050", "(1,)", new byte[8200]));
        NpyReader reader = NpyReader.open(input);
        input.failAt = input.position + 8193;
        assertSame(input.failure, assertThrows(IOException.class, reader::readString));
        assertTrue(input.failed);
        assertEquals(input.failAt, input.position);
        int calls = input.calls;
        assertFailed(reader, input.failure);
        reader.close();
        assertFailed(reader, input.failure);
        assertEquals(calls, input.calls);
    }

    @Test
    void singleByteOnlyStreamsStopAtEachElementAndPayloadBoundary() throws IOException {
        for (String descriptor : List.of("|S8", "<U2", ">U2")) {
            byte[] element = descriptor.contains("S") ? "ABCDEFGH".getBytes(StandardCharsets.US_ASCII)
                    : unicode(descriptor.substring(0, 1), 'A', 0x1f600);
            TransientFailureInput input = new TransientFailureInput(
                    npy(descriptor, "(2,)", concat(concat(element, element), new byte[]{99})));
            assertFalse(input.markSupported());
            try (NpyReader reader = NpyReader.open(input)) {
                int start = input.position;
                int calls = input.calls;
                for (int i = 1; i <= 2; i++) {
                    if (descriptor.contains("S")) {
                        assertEquals("ABCDEFGH", reader.readString(StandardCharsets.US_ASCII));
                    } else {
                        assertEquals("A\ud83d\ude00", reader.readString());
                    }
                    assertEquals(start + i * element.length, input.position);
                    assertEquals(calls + i * element.length, input.calls);
                }
                assertFalse(reader.hasNext());
                assertThrows(NoSuchElementException.class, () -> readCompatible(reader));
                assertEquals(start + 2 * element.length, input.position);
                assertEquals(calls + 2 * element.length, input.calls);
            }
            assertEquals(99, input.read());
        }
    }

    @Test
    void concatenatedFilesAndStreamOwnershipRemainUnchanged() throws IOException {
        byte[] data = npy("|S1", "(2,)", new byte[]{'A', 'B'});
        ProbeInput caller = new ProbeInput(concat(data, npy("<U1", "()", unicode("<", 0x1f600))));
        try (NpyReader reader = NpyReader.open(caller)) {
            assertArrayEquals(new byte[]{'A'}, reader.readBytes());
            assertEquals("B", reader.readString(StandardCharsets.UTF_8));
        }
        try (NpyReader reader = NpyReader.open(caller)) {
            assertEquals("\ud83d\ude00", reader.readString());
        }
        assertFalse(caller.closed);
        for (boolean owned : List.of(false, true)) {
            for (boolean fail : List.of(false, true)) {
                ProbeInput input = new ProbeInput(fail
                        ? npy("<U1", "(1,)", unicode("<", 0xd800)) : data);
                NpyReader reader = owned ? NpyReader.open(TrackingPath.forInput(input)) : NpyReader.open(input);
                if (fail) {
                    assertThrows(IOException.class, reader::readString);
                } else {
                    reader.readBytes();
                }
                int calls = input.calls;
                reader.close();
                reader.close();
                assertEquals(owned, input.closed);
                assertEquals(owned ? 1 : 0, input.closeCalls);
                assertEquals(calls, input.calls);
                assertThrows(IllegalStateException.class, reader::readBytes);
                assertThrows(IllegalStateException.class, reader::readString);
                assertThrows(IllegalStateException.class, () -> reader.readString(null));
                assertNotNull(reader.header());
            }
        }
    }

    private static void readCompatible(NpyReader reader) throws IOException {
        if (reader.dtype().kind() == NpyDType.Kind.BYTE_STRING) {
            reader.readBytes();
        } else {
            reader.readString();
        }
    }

    private static void assertFailed(NpyReader reader, ProbeInput input, IOException failure) {
        int calls = input.calls;
        assertFailed(reader, failure);
        assertEquals(calls, input.calls);
    }

    private static void assertFailed(NpyReader reader, IOException failure) {
        for (ReadAction action : List.<ReadAction>of(NpyReader::readBytes, NpyReader::readString,
                readerValue -> readerValue.readString(StandardCharsets.UTF_8),
                readerValue -> readerValue.readString(null), NpyReader::readLong,
                NpyReader::readUnsignedLong, NpyReader::readFloat, NpyReader::readDouble, NpyReader::readBoolean,
                NpyReader::hasNext)) {
            assertSame(failure, assertThrows(IllegalStateException.class, () -> action.read(reader)).getCause());
        }
    }

    private static void assertTransientFailure(String descriptor, byte[] element, ReadAction action,
                                               int completedElements) throws IOException {
        for (int offset = 1; offset < element.length; offset++) {
            TransientFailureInput input = new TransientFailureInput(
                    npy(descriptor, "(2,)", concat(concat(element, element), new byte[]{99})));
            assertFalse(input.markSupported());
            NpyReader reader = NpyReader.open(input);
            try {
                for (int i = 0; i < completedElements; i++) {
                    action.read(reader);
                }
                input.failAt = input.position + offset;
                IOException failure = assertThrows(IOException.class, () -> action.read(reader),
                        descriptor + ", completed=" + completedElements + ", offset=" + offset);
                assertSame(input.failure, failure);
                assertTrue(input.failed);
                assertEquals(input.failAt, input.position);
                int calls = input.calls;
                assertFailed(reader, failure);
                assertEquals(calls, input.calls);
                reader.close();
                assertFailed(reader, failure);
                assertEquals(calls, input.calls);
                assertEquals(input.failAt, input.position);
            } finally {
                reader.close();
            }
        }
    }

    private static InputStream fixture(String name) throws IOException {
        try (InputStream input = NpyStringStreamingTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-values/" + name)) {
            assertNotNull(input, name);
            return new ByteArrayInputStream(input.readAllBytes());
        }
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

    private static byte[] concat(byte[] first, byte[] second) {
        byte[] result = Arrays.copyOf(first, first.length + second.length);
        System.arraycopy(second, 0, result, first.length, second.length);
        return result;
    }

    private static Charset testCharset(float maxChars) {
        return new Charset("test-charset", new String[0]) {
            @Override
            public boolean contains(Charset charset) {
                return false;
            }

            @Override
            public CharsetDecoder newDecoder() {
                return new CharsetDecoder(this, 1, maxChars) {
                    @Override
                    protected CoderResult decodeLoop(ByteBuffer input, CharBuffer output) {
                        return input.hasRemaining() ? CoderResult.unmappableForLength(1) : CoderResult.UNDERFLOW;
                    }
                };
            }

            @Override
            public CharsetEncoder newEncoder() {
                throw new UnsupportedOperationException();
            }
        };
    }

    @FunctionalInterface
    private interface ReadAction {
        void read(NpyReader reader) throws IOException;
    }

    private static final class TransientFailureInput extends InputStream {
        private final byte[] bytes;
        private final IOException failure = new IOException("injected transient read failure");
        private int failAt = -1;
        private int position;
        private int calls;
        private boolean failed;

        private TransientFailureInput(byte[] bytes) {
            this.bytes = bytes;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position == failAt && !failed) {
                failed = true;
                throw failure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
        }
    }

    private static final class ProbeInput extends InputStream {
        private final byte[] bytes;
        private final IOException failure = new IOException("injected read failure");
        private int position;
        private int calls;
        private int closeCalls;
        private int failAt = -1;
        private int payloadEnd = Integer.MAX_VALUE;
        private int chunk = Integer.MAX_VALUE;
        private boolean zeroReads;
        private boolean closed;

        private ProbeInput(byte[] bytes) {
            this.bytes = bytes;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position == failAt) {
                throw failure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
        }

        @Override
        public int read(byte[] target, int offset, int length) throws IOException {
            calls++;
            assertTrue(length <= payloadEnd - position, "read request crosses payload boundary");
            if (position == failAt) {
                throw failure;
            }
            if (zeroReads) {
                return 0;
            }
            if (position == bytes.length) {
                return -1;
            }
            int count = Math.min(Math.min(length, chunk), bytes.length - position);
            if (failAt >= 0) {
                count = Math.min(count, failAt - position);
            }
            System.arraycopy(bytes, position, target, offset, count);
            position += count;
            return count;
        }

        @Override
        public void close() {
            closeCalls++;
            closed = true;
        }
    }
}
