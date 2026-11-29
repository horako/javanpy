package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.CharBuffer;
import java.nio.ReadOnlyBufferException;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.CoderResult;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;
import java.util.NoSuchElementException;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredStringReaderTest {
    private static final String ZERO = "[('s','S0'),('u','<U0'),('s2','S0'),('u2','>U0')]";

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void numpyMixedRecordsPreserveFieldOrderEndiannessBoundariesAndSnapshots(int version) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v" + version + "_string_mixed.npy"));
        NpyRecord first;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(NpyVersion.values()[version - 1], reader.version());
            assertEquals(List.of(2L), reader.shape());
            assertEquals(2, reader.elementCount());
            assertEquals(98, reader.dtype().itemWidthBytes());
            assertEquals(List.of(0L, 80L, 84L, 86L, 98L, 98L),
                    reader.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
            int headerEnd = input.position;
            input.boundary = headerEnd + 98;
            first = reader.readRecord();
            assertMixed(first, "Praha", 1400000, "A\0B");
            assertSame(reader.dtype(), first.dtype());
            assertEquals(input.boundary, input.position);
            int calls = input.calls;
            assertTrue(reader.hasNext());
            assertEquals(calls, input.calls);
            input.boundary += 98;
            assertMixed(reader.readRecord(), "P\u0159\u00edbram", 33000, "\ud83d\ude00");
            assertEquals(input.boundary, input.position);
            assertExhausted(reader, input);
            assertMixed(first, "Praha", 1400000, "A\0B");
        }
        assertMixed(first, "Praha", 1400000, "A\0B");
        assertEquals(0, input.closeCalls);
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 3})
    void numpyValuesCoverPaddingEmbeddedNulsArbitraryBytesAndUnicodeScalars(int version) throws IOException {
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(fixture("v" + version + "_string_values.npy"));
            try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(preserve))) {
                assertEquals(58, reader.dtype().itemWidthBytes());
                NpyRecord first = reader.readRecord();
                byte[] expected = preserve ? new byte[]{'A', 0, 'B', 0, 0, 0, 0, 0}
                        : new byte[]{'A', 0, 'B'};
                assertArrayEquals(expected, first.getBytes("bytes"));
                assertEquals(preserve ? "A\0B\0\0\0\0\0" : "A\0B",
                        first.getString("bytes", StandardCharsets.US_ASCII));
                assertEquals("A\0B", first.getString("text_le"));
                assertEquals("\ud83d\ude00\0Z", first.getString("text_be"));
                assertEquals(-1, first.getLong("number"));
                byte[] exported = first.getBytes("bytes");
                exported[0] = 'X';
                assertArrayEquals(expected, first.getBytes("bytes"));

                NpyRecord second = reader.readRecord();
                byte[] utf8 = "P\u0159\u00ed".getBytes(StandardCharsets.UTF_8);
                assertArrayEquals(preserve ? Arrays.copyOf(utf8, 8) : utf8, second.getBytes("bytes"));
                assertEquals("P\u0159\u00ed" + (preserve ? "\0\0\0" : ""),
                        second.getString("bytes", StandardCharsets.UTF_8));
                assertEquals("P\u0159\u00ed", second.getString("text_le"));
                assertEquals("\u017dlu\u0165", second.getString("text_be"));
                assertEquals(0x1234, second.getLong("number"));
                int calls = input.calls;
                assertThrows(CharacterCodingException.class,
                        () -> second.getString("bytes", StandardCharsets.US_ASCII));
                assertTrue(reader.hasNext());
                assertEquals(calls, input.calls);

                NpyRecord third = reader.readRecord();
                byte[] arbitrary = {(byte) 0xff, (byte) 0x80};
                assertArrayEquals(preserve ? Arrays.copyOf(arbitrary, 8) : arbitrary, third.getBytes("bytes"));
                assertThrows(MalformedInputException.class,
                        () -> third.getString("bytes", StandardCharsets.UTF_8));
                assertEquals("\u00ff\u0080" + (preserve ? "\0\0\0\0\0\0" : ""),
                        third.getString("bytes", StandardCharsets.ISO_8859_1));
                assertEquals("\ud83d\ude00", third.getString("text_le"));
                assertEquals("\ufeff\ufdd0" + new String(Character.toChars(0x10ffff)),
                        third.getString("text_be"));
                assertEquals(-32768, third.getLong("number"));
                assertArrayEquals(new byte[0], third.getBytes("zero_s"));
                assertEquals("", third.getString("zero_u"));
                assertExhausted(reader, input);
                assertArrayEquals(expected, first.getBytes("bytes"));
            }
        }
    }

    @Test
    void stringAccessorsPreserveLookupDtypeAndCharsetExceptionPrecedence() throws IOException {
        String descriptor = "[('s','S1'),('u','<U1'),('n','<i4'),('\u00e9','S0'),"
                + "('e\u0301','<U0'),('\ud83d\ude00','S0')]";
        ProbeInput input = new ProbeInput(npy(descriptor, "(1,)",
                concat(new byte[]{'A'}, unicode("<", 'B'), new byte[]{7, 0, 0, 0})));
        NpyRecord record;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            record = reader.readRecord();
            int calls = input.calls;
            for (String name : List.of("unknown", "S", " s", "s ")) {
                assertThrows(IllegalArgumentException.class, () -> record.getBytes(name));
                assertThrows(IllegalArgumentException.class, () -> record.getString(name));
                assertThrows(IllegalArgumentException.class, () -> record.getString(name, null));
            }
            assertThrows(NullPointerException.class, () -> record.getBytes(null));
            assertThrows(NullPointerException.class, () -> record.getString(null));
            assertThrows(NullPointerException.class, () -> record.getString(null, null));
            assertThrows(NullPointerException.class, () -> record.getString("s", null));
            for (String name : List.of("u", "n")) {
                assertThrows(IllegalArgumentException.class, () -> record.getBytes(name));
                assertThrows(IllegalArgumentException.class, () -> record.getString(name, null));
            }
            for (String name : List.of("s", "n")) {
                assertThrows(IllegalArgumentException.class, () -> record.getString(name));
            }
            for (String name : List.of("s", "u")) {
                assertThrows(IllegalArgumentException.class, () -> record.getLong(name));
                assertThrows(IllegalArgumentException.class, () -> record.getFloat(name));
                assertThrows(IllegalArgumentException.class, () -> record.getDouble(name));
                assertThrows(IllegalArgumentException.class, () -> record.getUnsignedLong(name));
                assertThrows(IllegalArgumentException.class, () -> record.getUnsignedLongBits(name));
            }
            assertArrayEquals(new byte[0], record.getBytes("\u00e9"));
            assertEquals("", record.getString("e\u0301"));
            assertArrayEquals(new byte[0], record.getBytes("\ud83d\ude00"));
            assertEquals(7, record.getLong("n"));
            assertExhausted(reader, input);
            assertEquals(calls, input.calls);
        }
        assertEquals("B", record.getString("u"));
        assertEquals("A", record.getString("s", StandardCharsets.US_ASCII));
    }

    @Test
    void charsetConversionIsFreshStrictSizeCheckedAndCannotMutateOrEscapeSnapshot() throws IOException {
        ProbeInput input = new ProbeInput(npy("[('s','S2')]", "(2,)", new byte[]{'A', 0, 'B', 0}));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            NpyRecord first = reader.readRecord();
            int calls = input.calls;
            int[] decoders = {0};
            Charset readonly = testCharset(1, "readonly", decoders);
            assertEquals("A", first.getString("s", readonly));
            assertEquals("A", first.getString("s", readonly));
            assertEquals(2, decoders[0]);
            for (String behavior : List.of("malformed", "unmappable", "flush")) {
                assertThrows(CharacterCodingException.class,
                        () -> first.getString("s", testCharset(1, behavior, decoders)));
            }
            IOException limit = assertThrows(IOException.class,
                    () -> first.getString("s", testCharset(NpyStringDecoder.MAX_STRING_CHARS, "", decoders)));
            assertTrue(limit.getMessage().contains("UTF-16 code-unit limit"));
            assertArrayEquals(new byte[]{'A'}, first.getBytes("s"));
            assertTrue(reader.hasNext());
            assertEquals(calls, input.calls);
            assertEquals("B", reader.readRecord().getString("s", StandardCharsets.US_ASCII));
            assertEquals("A", first.getString("s", StandardCharsets.US_ASCII));
        }
    }

    @Test
    void bytePaddingPrecedesStrictMultibyteCharsetConversionWithoutInvalidatingReader() throws IOException {
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(npy("[('s','S2')]", "(2,)", new byte[]{'A', 0, 'B', 0}));
            try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(preserve))) {
                NpyRecord first = reader.readRecord();
                int calls = input.calls;
                if (preserve) {
                    assertEquals("A", first.getString("s", StandardCharsets.UTF_16LE));
                } else {
                    assertThrows(MalformedInputException.class,
                            () -> first.getString("s", StandardCharsets.UTF_16LE));
                }
                assertTrue(reader.hasNext());
                assertEquals(calls, input.calls);
                assertArrayEquals(preserve ? new byte[]{'B', 0} : new byte[]{'B'},
                        reader.readRecord().getBytes("s"));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"U2", "=U2"})
    void syntheticNativeUnicodeFieldsUseJvmByteOrder(String type) throws IOException {
        byte[] payload = ByteBuffer.allocate(9).order(ByteOrder.nativeOrder())
                .put((byte) 7).putInt(0x1f600).putInt(0).array();
        ProbeInput input = new ProbeInput(npy("[('n','|u1'),('u','" + type + "')]", "(1,)", payload));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(NpyDType.ByteOrder.NATIVE, reader.dtype().field("u").dtype().byteOrder());
            NpyRecord record = reader.readRecord();
            assertEquals(7, record.getLong("n"));
            assertEquals("\ud83d\ude00", record.getString("u"));
            assertExhausted(reader, input);
        }
    }

    @ParameterizedTest
    @ValueSource(longs = {0, 3, Long.MAX_VALUE})
    void zeroByteRecordsAreShapeDrivenAndNeverProbePayload(long count) throws Exception {
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(npy(ZERO, "(" + count + ",)", new byte[]{99}));
            try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(preserve))) {
                assertEquals(count, reader.elementCount());
                assertEquals(0, reader.dtype().itemWidthBytes());
                assertEquals(List.of(0L, 0L, 0L, 0L),
                        reader.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
                int headerEnd = input.position;
                input.boundary = headerEnd;
                int calls = input.calls;
                for (int i = 0; i < Math.min(count, 3); i++) {
                    assertTrue(reader.hasNext());
                    NpyRecord record = reader.readRecord();
                    assertArrayEquals(new byte[0], record.getBytes("s"));
                    assertArrayEquals(new byte[0], record.getBytes("s2"));
                    assertEquals("", record.getString("u"));
                    assertEquals("", record.getString("u2"));
                    assertEquals("", record.getString("s", StandardCharsets.UTF_8));
                    assertEquals(calls, input.calls);
                    assertEquals(headerEnd, input.position);
                }
                if (count <= 3) {
                    assertExhausted(reader, input);
                } else {
                    assertTrue(reader.hasNext());
                }
                assertEquals(calls, input.calls);
                if (count == 0) {
                    assertNoWorkspace(reader);
                }
            }
            input.boundary++;
            assertEquals(99, input.read());
            assertEquals(0, input.closeCalls);
        }
    }

    @Test
    void zeroWidthFieldsCanPrecedePositiveWidthFieldsAtTheSameOffsets() throws IOException {
        String descriptor = "[('a','S0'),('b','=U0'),('c','<i4'),"
                + "('d','S0'),('e','>U0'),('f','|u1')]";
        ProbeInput input = new ProbeInput(npy(descriptor, "(2,)",
                new byte[]{7, 0, 0, 0, (byte) 255, -1, -1, -1, -1, 42}));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(List.of(0L, 0L, 0L, 4L, 4L, 4L),
                    reader.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
            NpyRecord first = reader.readRecord();
            NpyRecord second = reader.readRecord();
            assertEquals(7, first.getLong("c"));
            assertEquals(255, first.getLong("f"));
            assertEquals(-1, second.getLong("c"));
            assertEquals(42, second.getLong("f"));
            for (NpyRecord record : List.of(first, second)) {
                assertArrayEquals(new byte[0], record.getBytes("a"));
                assertArrayEquals(new byte[0], record.getBytes("d"));
                assertEquals("", record.getString("b"));
                assertEquals("", record.getString("e"));
            }
            assertExhausted(reader, input);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void numpyEmptyAndZeroByteArraysAllocateOnlyWhenARecordIsRequested(int version) throws Exception {
        for (String kind : List.of("empty", "zero")) {
            ProbeInput input = new ProbeInput(fixture("v" + version + "_string_" + kind + ".npy"));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                assertNoWorkspace(reader);
                int calls = input.calls;
                while (reader.hasNext()) {
                    NpyRecord record = reader.readRecord();
                    assertArrayEquals(new byte[0], record.getBytes("bytes"));
                    assertEquals("", record.getString("unicode"));
                }
                assertExhausted(reader, input);
                assertEquals(calls, input.calls);
            }
        }
    }

    @Test
    void enforcesPerElementLimitsBeforePayloadButAllowsEmptyWideLayouts() throws Exception {
        for (String type : List.of("|S" + (NpyStringDecoder.MAX_STRING_BYTES + 1),
                "<U" + (NpyStringDecoder.MAX_STRING_BYTES / 4 + 1), ">U2305843009213693951")) {
            for (boolean owned : List.of(false, true)) {
                ProbeInput input = new ProbeInput(npy("[('wide','" + type + "')]", "(1,)", new byte[]{99}));
                IOException error = assertThrows(IOException.class, () -> {
                    if (owned) {
                        NpyReader.openStructured(TrackingPath.forInput(input));
                    } else {
                        NpyReader.openStructured(input);
                    }
                });
                assertTrue(error.getMessage().contains("String item width exceeds"));
                assertEquals(input.data.length - 1, input.position);
                assertEquals(input.position, input.calls);
                assertEquals(owned ? 1 : 0, input.closeCalls);
                ProbeInput empty = new ProbeInput(npy("[('wide','" + type + "')]", "(0,)", new byte[]{99}));
                try (NpyStructuredReader reader = NpyReader.openStructured(empty)) {
                    assertExhausted(reader, empty);
                    assertNoWorkspace(reader);
                    assertEquals(empty.data.length - 1, empty.position);
                }
            }
        }
        for (String type : List.of("|S" + NpyStringDecoder.MAX_STRING_BYTES,
                "<U" + NpyStringDecoder.MAX_STRING_BYTES / 4)) {
            ProbeInput input = new ProbeInput(npy("[('wide','" + type + "')]", "(1,)", new byte[]{99}));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                assertTrue(reader.hasNext());
                assertNoWorkspace(reader);
                assertEquals(input.data.length - 1, input.position);
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"<", ">"})
    void invalidUnicodeInvalidatesBeforeLaterFieldsAndKeepsCompletedRecords(String marker) throws IOException {
        for (int point : new int[]{0xd800, 0xdfff, 0x110000, -1, Integer.MIN_VALUE}) {
            String descriptor = "[('s','S2'),('u','" + marker + "U1'),('n','|u1')]";
            byte[] good = concat(new byte[]{'A', 0}, unicode(marker, 'B'), new byte[]{7});
            byte[] bad = concat(new byte[]{'X', 0}, unicode(marker, point), new byte[]{99});
            ProbeInput input = new ProbeInput(npy(descriptor, "(2,)", concat(good, bad)));
            NpyRecord first;
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                first = reader.readRecord();
                input.boundary = input.position + 6;
                IOException failure = assertThrows(IOException.class, reader::readRecord);
                assertTrue(failure.getMessage().contains("Invalid Unicode scalar 0x"
                        + Long.toHexString(Integer.toUnsignedLong(point))));
                assertTrue(failure.getMessage().contains("at slot 0"));
                assertEquals(input.boundary, input.position);
                assertFailed(reader, input, failure);
                assertArrayEquals(new byte[]{'A'}, first.getBytes("s"));
                assertEquals("B", first.getString("u"));
                assertEquals(7, first.getLong("n"));
            }
            assertArrayEquals(new byte[]{'A'}, first.getBytes("s"));
            assertEquals("B", first.getString("u"));
        }
    }

    @Test
    void numpyPaddedRecordsConsumeLeadingInterFieldAndTrailingBytesExactly() throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_string_padded.npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(28, reader.dtype().itemWidthBytes());
            int headerEnd = input.position;
            for (int row = 0; row < 2; row++) {
                input.boundary = headerEnd + (row + 1) * 28;
                NpyRecord record = reader.readRecord();
                assertEquals(row == 0 ? "A" : "\ud83d\ude00", record.getString("city"));
                assertArrayEquals((row == 0 ? "CZ" : "GB").getBytes(StandardCharsets.US_ASCII),
                        record.getBytes("country"));
                assertEquals(row == 0 ? 7 : 42, record.getLong("population"));
                assertArrayEquals(new byte[0], record.getBytes("bytes_zero"));
                assertEquals("", record.getString("unicode_zero"));
                assertEquals(input.boundary, input.position);
            }
            assertExhausted(reader, input);
        }
    }

    @Test
    void everyStringAndPaddingTruncationIsAtomicAndPermanentlyInvalidates() throws IOException {
        byte[] data = fixture("v1_string_padded.npy");
        int headerEnd = data.length - 56;
        for (int cut = 0; cut < 56; cut++) {
            ProbeInput input = new ProbeInput(Arrays.copyOf(data, headerEnd + cut));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                NpyRecord first = cut >= 28 ? reader.readRecord() : null;
                EOFException failure = assertThrows(EOFException.class, reader::readRecord, "cut " + cut);
                assertEquals("Truncated NPY payload: expected 28 bytes for an element, received " + cut % 28,
                        failure.getMessage());
                assertEquals(headerEnd + cut, input.position);
                assertFailed(reader, input, failure);
                if (first != null) {
                    assertArrayEquals(new byte[]{'C', 'Z'}, first.getBytes("country"));
                    assertEquals("A", first.getString("city"));
                    assertEquals(7, first.getLong("population"));
                }
            }
            assertEquals(0, input.closeCalls);
        }
    }

    @Test
    void everyTransientStringAndPaddingFailurePreservesIdentityWithoutSubsequentReads() throws IOException {
        byte[] data = fixture("v1_string_padded.npy");
        int headerEnd = data.length - 56;
        for (int offset = 0; offset < 56; offset++) {
            ProbeInput input = new ProbeInput(data);
            input.failAt = headerEnd + offset;
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                NpyRecord first = offset >= 28 ? reader.readRecord() : null;
                assertSame(input.failure, assertThrows(IOException.class, reader::readRecord));
                assertEquals(headerEnd + offset, input.position);
                assertEquals(input.position + 1, input.calls);
                assertFailed(reader, input, input.failure);
                if (first != null) {
                    assertArrayEquals(new byte[]{'C', 'Z'}, first.getBytes("country"));
                    assertEquals("A", first.getString("city"));
                }
            }
            assertEquals(Byte.toUnsignedInt(data[headerEnd + offset]), input.read());
            assertEquals(0, input.closeCalls);
        }
    }

    @Test
    void unicodeChunkBoundariesKeepWholeRecordOffsetsAndOriginalFailures() throws IOException {
        byte[] slots = new byte[8200];
        ByteBuffer.wrap(slots).order(ByteOrder.BIG_ENDIAN).putInt(8192, 0x1f600);
        byte[] payload = concat(new byte[]{'A', 0, 0}, slots, new byte[]{7});
        byte[] data = npy("[('s','S3'),('u','>U2050'),('n','|u1')]", "(1,)", payload);
        ProbeInput good = new ProbeInput(data);
        try (NpyStructuredReader reader = NpyReader.openStructured(good)) {
            NpyRecord record = reader.readRecord();
            assertEquals("\0".repeat(2048) + "\ud83d\ude00", record.getString("u"));
            assertEquals(7, record.getLong("n"));
            assertExhausted(reader, good);
        }
        int cut = data.length - payload.length + 3 + 8193;
        ProbeInput truncated = new ProbeInput(Arrays.copyOf(data, cut));
        try (NpyStructuredReader reader = NpyReader.openStructured(truncated)) {
            EOFException failure = assertThrows(EOFException.class, reader::readRecord);
            assertTrue(failure.getMessage().contains("expected 8204 bytes"));
            assertTrue(failure.getMessage().contains("received 8196"));
            assertFailed(reader, truncated, failure);
        }
        ProbeInput transientFailure = new ProbeInput(data);
        transientFailure.failAt = cut;
        try (NpyStructuredReader reader = NpyReader.openStructured(transientFailure)) {
            assertSame(transientFailure.failure, assertThrows(IOException.class, reader::readRecord));
            assertEquals(cut, transientFailure.position);
            assertFailed(reader, transientFailure, transientFailure.failure);
        }
        ByteBuffer.wrap(slots).order(ByteOrder.BIG_ENDIAN).putInt(8196, 0xd800);
        ProbeInput invalid = new ProbeInput(npy("[('u','>U2050')]", "(1,)", slots));
        try (NpyStructuredReader reader = NpyReader.openStructured(invalid)) {
            IOException error = assertThrows(IOException.class, reader::readRecord);
            assertTrue(error.getMessage().contains("at slot 2049"));
            assertFailed(reader, invalid, error);
        }
    }

    @Test
    void concatenatedFilesIncludingZeroByteRecordsRemainAtExactBoundaries() throws IOException {
        byte[] first = fixture("v1_string_padded.npy");
        byte[] zero = npy(ZERO, "(3,)", new byte[0]);
        byte[] scalar = scalarNpy();
        ProbeInput input = new ProbeInput(concat(first, zero, scalar));
        input.boundary = first.length;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            reader.readRecord();
            reader.readRecord();
            assertExhausted(reader, input);
        }
        assertEquals(first.length, input.position);
        input.boundary += zero.length;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            int calls = input.calls;
            for (int i = 0; i < 3; i++) {
                reader.readRecord();
            }
            assertExhausted(reader, input);
            assertEquals(calls, input.calls);
        }
        assertEquals(first.length + zero.length, input.position);
        input.boundary += scalar.length;
        try (NpyReader reader = NpyReader.open(input)) {
            assertEquals(99, reader.readLong());
            assertFalse(reader.hasNext());
        }
        assertEquals(input.data.length, input.position);
        assertEquals(input.position, input.calls);
        assertEquals(0, input.closeCalls);
    }

    @Test
    void readAndCloseFailuresAreIdentitySafeAndSnapshotsSurviveOwnedAndCallerClose() throws IOException {
        byte[] data = fixture("v1_string_values.npy");
        for (boolean owned : List.of(false, true)) {
            for (String closing : List.of("none", "same", "distinct")) {
                ProbeInput input = new ProbeInput(data);
                input.closeFailure = closing.equals("same") ? input.failure
                        : closing.equals("distinct") ? new IOException("close failed") : null;
                NpyStructuredReader reader = owned ? NpyReader.openStructured(TrackingPath.forInput(input))
                        : NpyReader.openStructured(input);
                NpyRecord first = reader.readRecord();
                input.failAt = input.position + 1;
                IOException primary = assertThrows(IOException.class, () -> {
                    try (reader) {
                        reader.readRecord();
                    }
                });
                assertSame(input.failure, primary);
                assertArrayEquals(owned && closing.equals("distinct") ? new Throwable[]{input.closeFailure}
                        : new Throwable[0], primary.getSuppressed());
                assertEquals(owned ? 1 : 0, input.closeCalls);
                assertFailed(reader, input, primary);
                assertEquals(List.of(3L), reader.shape());
                assertEquals(NpyVersion.V1_0, reader.version());
                assertArrayEquals(new byte[]{'A', 0, 'B'}, first.getBytes("bytes"));
                assertEquals("A\0B", first.getString("text_le"));
                assertEquals("\ud83d\ude00\0Z", first.getString("text_be"));
                assertEquals(-1, first.getLong("number"));
                reader.close();
                assertEquals(owned ? 1 : 0, input.closeCalls);
            }
        }
    }

    @Test
    void ownedEarlyCloseDoesNotDrainAndPropagatesDistinctCloseFailureOnce() throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_string_values.npy"));
        input.closeFailure = new IOException("close failed");
        NpyStructuredReader reader = NpyReader.openStructured(TrackingPath.forInput(input));
        int calls = input.calls;
        assertSame(input.closeFailure, assertThrows(IOException.class, reader::close));
        reader.close();
        assertEquals(1, input.closeCalls);
        assertEquals(calls, input.calls);
        assertEquals(3, reader.elementCount());
        assertThrows(IllegalStateException.class, reader::hasNext);
        assertThrows(IllegalStateException.class, reader::readRecord);
        assertEquals(calls, input.calls);
    }

    @Test
    void numericOnlyRecordsDoNotAllocateStringWorkspace() throws Exception {
        ProbeInput input = new ProbeInput(npy("[('n','<i4')]", "(1,)", new byte[]{7, 0, 0, 0}));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertNoWorkspace(reader);
            assertEquals(7, reader.readRecord().getLong("n"));
            assertNull(workspace(reader, "byteValues"));
            assertNull(workspace(reader, "stringValues"));
        }
    }

    @Test
    void multipleByteFieldsKeepIndependentSnapshotsAfterAdvanceAndPartialFailure() throws IOException {
        String descriptor = "[('short','S2'),('u','>U1'),('long','S5')]";
        byte[] firstRow = concat(new byte[]{'A', 0}, unicode(">", 0x1f600), new byte[]{'K', 0, 'X', 0, 0});
        byte[] secondRow = concat(new byte[]{'B', 0}, unicode(">", 'Z'), new byte[]{'L', 0, 'Y', 0, 0});
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(3,)", concat(firstRow, secondRow, secondRow)));
            NpyRecord first;
            NpyRecord second;
            try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(preserve))) {
                first = reader.readRecord();
                second = reader.readRecord();
                first.getBytes("short")[0] = '!';
                first.getBytes("long")[0] = '!';
                input.failAt = input.position + 8;
                assertSame(input.failure, assertThrows(IOException.class, reader::readRecord));
                assertFailed(reader, input, input.failure);
                assertArrayEquals(preserve ? new byte[]{'A', 0} : new byte[]{'A'}, first.getBytes("short"));
                assertArrayEquals(preserve ? new byte[]{'K', 0, 'X', 0, 0} : new byte[]{'K', 0, 'X'},
                        first.getBytes("long"));
                assertArrayEquals(preserve ? new byte[]{'B', 0} : new byte[]{'B'}, second.getBytes("short"));
                assertArrayEquals(preserve ? new byte[]{'L', 0, 'Y', 0, 0} : new byte[]{'L', 0, 'Y'},
                        second.getBytes("long"));
            }
            assertEquals('A', first.getBytes("short")[0]);
            assertEquals('K', first.getBytes("long")[0]);
            assertEquals("\ud83d\ude00", first.getString("u"));
            assertEquals('B', second.getBytes("short")[0]);
        }
    }

    @Test
    void decodesByteAndSupplementaryUnicodeFieldsAtSixteenMiBWidthOnce() throws IOException {
        int width = 16 * 1024 * 1024;
        assertEquals(width, NpyStringDecoder.MAX_STRING_BYTES);
        byte[] header = npy("[('s','S" + width + "'),('u','>U" + width / 4 + "')]", "(1,)", new byte[0]);
        InputStream input = new InputStream() {
            private int position;
            @Override public int read() {
                int offset = position++ - header.length;
                if (offset < 0) {
                    return Byte.toUnsignedInt(header[position - 1]);
                }
                assertTrue(offset < 2 * width, "read past payload");
                if (offset < width) {
                    return offset == 0 ? 'A' : offset == width - 1 ? 'Z' : 0;
                }
                int shift = (3 - (offset - width) % 4) * 8;
                return (0x1f600 >>> shift) & 0xff;
            }
        };
        NpyRecord record;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            record = reader.readRecord();
            assertFalse(reader.hasNext());
        }
        byte[] bytes = record.getBytes("s");
        assertEquals(width, bytes.length);
        assertEquals('A', bytes[0]);
        assertEquals(0, bytes[width / 2]);
        assertEquals('Z', bytes[width - 1]);
        String value = record.getString("u");
        assertEquals(width / 2, value.length());
        assertEquals(0x1f600, value.codePointAt(0));
        assertEquals(0x1f600, value.codePointBefore(value.length()));
        assertEquals(width / 4, value.codePointCount(0, value.length()));
    }

    @Test
    void extremePaddingDoesNotAllocateRecordSizedStorageAndPayloadArithmeticIsChecked() throws Exception {
        String descriptor = "[('s','S0'),('u','<U0'),('', '|V9223372036854775807')]";
        ProbeInput input = new ProbeInput(npy(descriptor, "(1,)", new byte[]{99}));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(Long.MAX_VALUE, reader.dtype().itemWidthBytes());
            EOFException failure = assertThrows(EOFException.class, reader::readRecord);
            assertTrue(failure.getMessage().contains("expected 9223372036854775807 bytes"));
            assertTrue(failure.getMessage().contains("received 1"));
            assertEquals(8, ((byte[]) workspace(reader, "scratch")).length);
            assertEquals(0, ((byte[][]) workspace(reader, "byteValues"))[0].length);
            assertFailed(reader, input, failure);
        }
        ProbeInput overflow = new ProbeInput(npy(descriptor, "(2,)", new byte[]{99}));
        IOException error = assertThrows(IOException.class, () -> NpyReader.openStructured(overflow));
        assertTrue(error.getMessage().contains("payload size"));
        assertEquals(overflow.data.length - 1, overflow.position);
        assertEquals(overflow.position, overflow.calls);
        ProbeInput empty = new ProbeInput(npy(descriptor, "(0,)", new byte[]{99}));
        try (NpyStructuredReader reader = NpyReader.openStructured(empty)) {
            assertExhausted(reader, empty);
            assertNoWorkspace(reader);
            assertEquals(empty.data.length - 1, empty.position);
        }
    }

    private static void assertMixed(NpyRecord record, String city, long population, String unicode) throws IOException {
        assertEquals(city, record.getString("city"));
        assertEquals(population, record.getLong("population"));
        assertArrayEquals(new byte[]{'C', 'Z'}, record.getBytes("country"));
        assertEquals("CZ", record.getString("country", StandardCharsets.US_ASCII));
        assertEquals(unicode, record.getString("unicode_be"));
        assertArrayEquals(new byte[0], record.getBytes("bytes_zero"));
        assertEquals("", record.getString("unicode_zero"));
    }

    private static void assertExhausted(NpyStructuredReader reader, ProbeInput input) {
        int calls = input.calls;
        assertFalse(reader.hasNext());
        assertThrows(NoSuchElementException.class, reader::readRecord);
        assertEquals(calls, input.calls);
    }

    private static void assertFailed(NpyStructuredReader reader, ProbeInput input, IOException failure) {
        int calls = input.calls;
        assertSame(failure, assertThrows(IllegalStateException.class, reader::readRecord).getCause());
        assertSame(failure, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
        assertNotNull(reader.header());
        assertSame(reader.dtype(), reader.header().dtype());
        assertEquals(calls, input.calls);
    }

    private static void assertNoWorkspace(NpyStructuredReader reader) throws ReflectiveOperationException {
        for (String name : List.of("values", "scratch", "byteValues", "stringValues")) {
            assertNull(workspace(reader, name), name);
        }
    }

    private static Object workspace(NpyStructuredReader reader, String name) throws ReflectiveOperationException {
        var field = NpyStructuredReader.class.getDeclaredField(name);
        field.setAccessible(true);
        return field.get(reader);
    }

    private static byte[] fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredStringReaderTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return input.readAllBytes();
        }
    }

    private static byte[] npy(String descriptor, String shape, byte[] payload) throws IOException {
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': False, 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.UTF_8);
        return concat(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0,
                (byte) header.length, (byte) (header.length >>> 8), 0, 0}, header, payload);
    }

    private static byte[] scalarNpy() throws IOException {
        return npy("'|i1'", "(1,)", new byte[]{99});
    }

    private static byte[] concat(byte[]... parts) throws IOException {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        for (byte[] part : parts) {
            output.write(part);
        }
        return output.toByteArray();
    }

    private static byte[] unicode(String marker, int... points) {
        ByteOrder order = marker.equals("<") ? ByteOrder.LITTLE_ENDIAN : ByteOrder.BIG_ENDIAN;
        ByteBuffer bytes = ByteBuffer.allocate(points.length * Integer.BYTES).order(order);
        for (int point : points) {
            bytes.putInt(point);
        }
        return bytes.array();
    }

    private static Charset testCharset(float expansion, String behavior, int[] decoders) {
        return new Charset("test-" + behavior, null) {
            @Override public boolean contains(Charset charset) { return false; }
            @Override public CharsetEncoder newEncoder() { throw new UnsupportedOperationException(); }
            @Override public CharsetDecoder newDecoder() {
                decoders[0]++;
                return new CharsetDecoder(this, 1, expansion) {
                    @Override protected CoderResult decodeLoop(ByteBuffer input, CharBuffer output) {
                        if (behavior.equals("malformed") && input.hasRemaining()) {
                            return CoderResult.malformedForLength(1);
                        }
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
        private int boundary = Integer.MAX_VALUE;
        private int closeCalls;
        private IOException closeFailure;

        private ProbeInput(byte[] data) { this.data = data; }

        @Override public int read() throws IOException {
            calls++;
            assertTrue(position < boundary, "read past boundary " + boundary);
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
