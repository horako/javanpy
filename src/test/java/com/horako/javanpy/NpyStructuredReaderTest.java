package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.NoSuchElementException;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredReaderTest {
    private static final String PADDED = "[('', '|V3'), ('tag', '|u1'), ('', '|V12'), "
            + "('value', '>f8'), ('', '|V3'), ('code', '<u2'), ('', '|V11')]";
    private static final List<RecordAccess> ACCESSORS = List.of(
            NpyRecord::getLong, NpyRecord::getUnsignedLong, NpyRecord::getUnsignedLongBits,
            NpyRecord::getFloat, NpyRecord::getDouble);

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void calibrationFixtureStreamsEveryRecordWithoutReadAhead(int version) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v" + version + "_calibration.npy"));
        NpyRecord first;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertEquals(NpyVersion.values()[version - 1], reader.version());
            assertSame(reader.dtype(), reader.header().dtype());
            assertEquals(List.of(2001L), reader.shape());
            assertEquals(1, reader.rank());
            assertEquals(2001, reader.elementCount());
            assertFalse(reader.fortranOrder());
            assertEquals(16, reader.dtype().itemWidthBytes());
            assertEquals(0, reader.dtype().field("xp").offsetBytes());
            assertEquals(8, reader.dtype().field("fp").offsetBytes());
            assertThrows(UnsupportedOperationException.class, () -> reader.shape().add(2L));
            int payloadStart = input.position;
            first = null;
            for (int i = 0; i < 2001; i++) {
                int calls = input.calls;
                assertTrue(reader.hasNext());
                assertEquals(calls, input.calls);
                input.boundary = payloadStart + (i + 1) * 16;
                NpyRecord record = reader.readRecord();
                if (i == 0) {
                    first = record;
                }
                double xp = i / 2000.0;
                assertEquals(xp, record.getDouble("xp"));
                assertEquals(xp * xp, record.getDouble("fp"));
                assertEquals(input.boundary, input.position);
                assertEquals(calls + 16, input.calls);
                assertSame(reader.dtype(), record.dtype());
            }
            assertExhausted(reader, input);
            assertEquals(2001, reader.elementCount());
        }
        assertNotNull(first);
        assertEquals(0.0, first.getDouble("xp"));
        assertEquals(0.0, first.getDouble("fp"));
        assertFalse(input.closed);
    }

    @ParameterizedTest
    @ValueSource(strings = {"mixed", "le", "be"})
    void numericFixturesPreserveBoundariesRawBitsAndSnapshots(String order) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_stream_" + order + ".npy"));
        List<NpyRecord> records = new ArrayList<>();
        try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(true))) {
            assertEquals(42, reader.dtype().itemWidthBytes());
            long[] offsets = {0, 1, 2, 4, 6, 10, 14, 22, 30, 34};
            String[] formats = {"|i1", "|u1", "<i2", ">u2", ">i4", "<u4", "<i8", ">u8", "<f4", ">f8"};
            assertEquals(List.of("signed8", "unsigned8", "signed16", "unsigned16", "signed32", "unsigned32",
                            "signed64", "unsigned64", "float32", "float64"),
                    reader.dtype().fields().stream().map(NpyStructuredField::name).toList());
            for (int i = 0; i < offsets.length; i++) {
                assertEquals(offsets[i], reader.dtype().fields().get(i).offsetBytes());
                String expected = order.equals("mixed") || formats[i].startsWith("|") ? formats[i]
                        : (order.equals("le") ? "<" : ">") + formats[i].substring(1);
                assertEquals(expected, reader.dtype().fields().get(i).dtype().descriptor());
            }
            for (int row = 0; row < 8; row++) {
                NpyRecord record = reader.readRecord();
                assertMixedRow(record, row);
                records.add(record);
            }
            assertExhausted(reader, input);
        }
        int calls = input.calls;
        for (int row = 0; row < records.size(); row++) {
            assertMixedRow(records.get(row), row);
        }
        assertEquals(calls, input.calls);
    }

    @ParameterizedTest
    @ValueSource(strings = {"offsets", "aligned"})
    void consumesNonzeroSerializedPaddingAndPreservesOffsets(String layout) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_stream_" + layout + ".npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            long[] offsets = layout.equals("offsets") ? new long[]{3, 16, 27} : new long[]{0, 8, 16};
            int width = layout.equals("offsets") ? 40 : 24;
            assertEquals(width, reader.dtype().itemWidthBytes());
            for (int i = 0; i < offsets.length; i++) {
                assertEquals(offsets[i], reader.dtype().fields().get(i).offsetBytes());
            }
            int start = input.position;
            boolean[] occupied = new boolean[width];
            for (NpyStructuredField field : reader.dtype().fields()) {
                Arrays.fill(occupied, (int) field.offsetBytes(),
                        (int) (field.offsetBytes() + field.dtype().itemWidthBytes()), true);
            }
            for (int row = 0; row < 2; row++) {
                for (int i = 0; i < width; i++) {
                    if (!occupied[i]) {
                        assertEquals(0xa5, Byte.toUnsignedInt(input.bytes[start + row * width + i]));
                    }
                }
                input.boundary = start + (row + 1) * width;
                NpyRecord record = reader.readRecord();
                assertEquals(row == 0 ? 7 : 255, record.getLong("tag"));
                assertEquals(row == 0 ? -1.25 : 3.5, record.getDouble("value"));
                assertEquals(row == 0 ? 65535 : 0x1234, record.getLong("code"));
                assertEquals(input.boundary, input.position);
            }
            assertExhausted(reader, input);
        }
    }

    @Test
    void nativeOrderAndFortranFlagArePreserved() throws IOException {
        byte[] payload = ByteBuffer.allocate(16).order(ByteOrder.nativeOrder())
                .putLong(Long.MIN_VALUE).putDouble(-2.5).array();
        ProbeInput input = new ProbeInput(npy("[('i', '=i8'), ('f', '=f8')]", "(1,)", true, payload));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertTrue(reader.fortranOrder());
            NpyRecord record = reader.readRecord();
            assertEquals(Long.MIN_VALUE, record.getLong("i"));
            assertEquals(-2.5, record.getDouble("f"));
            assertExhausted(reader, input);
        }
    }

    @Test
    void fieldAccessIsExactCompatibleAndPerformsNoIo() throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_stream_mixed.npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            NpyRecord record = reader.readRecord();
            int calls = input.calls;
            for (NpyStructuredField field : record.dtype().fields()) {
                NpyDType type = field.dtype();
                boolean[] compatible = {
                        type.kind() == NpyDType.Kind.SIGNED_INTEGER
                                || (type.kind() == NpyDType.Kind.UNSIGNED_INTEGER && type.itemWidthBytes() < 8),
                        type.kind() == NpyDType.Kind.UNSIGNED_INTEGER && type.itemWidthBytes() == 8,
                        type.kind() == NpyDType.Kind.UNSIGNED_INTEGER && type.itemWidthBytes() == 8,
                        type.kind() == NpyDType.Kind.FLOAT && type.itemWidthBytes() == 4,
                        type.kind() == NpyDType.Kind.FLOAT && type.itemWidthBytes() == 8
                };
                for (int i = 0; i < ACCESSORS.size(); i++) {
                    RecordAccess access = ACCESSORS.get(i);
                    if (compatible[i]) {
                        access.get(record, field.name());
                    } else {
                        assertThrows(IllegalArgumentException.class, () -> access.get(record, field.name()));
                    }
                }
            }
            for (RecordAccess access : ACCESSORS) {
                assertThrows(NullPointerException.class, () -> access.get(record, null));
                for (String name : List.of("missing", "Signed8", "signed8 ", "")) {
                    assertThrows(IllegalArgumentException.class, () -> access.get(record, name));
                }
            }
            assertEquals(calls, input.calls);
            assertTrue(reader.hasNext());
            assertMixedRow(reader.readRecord(), 1);
        }
    }

    @Test
    void unicodeAndEscapedNamesRetainExactIdentity() throws IOException {
        String descriptor = "[('A', '<i2'), ('a', '>u8'), ('e\\u0301', '<f4'), "
                + "('\\U0001f600', '>f8'), ('quote\\'\\\\', '|u1')]";
        ByteArrayOutputStream payload = new ByteArrayOutputStream();
        payload.writeBytes(ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).putShort((short) -7).array());
        payload.writeBytes(ByteBuffer.allocate(8).putLong(-1).array());
        payload.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(1.5f).array());
        payload.writeBytes(ByteBuffer.allocate(8).putDouble(-2.5).array());
        payload.write(255);
        try (NpyStructuredReader reader = NpyReader.openStructured(
                new ProbeInput(npy(descriptor, "(1,)", false, payload.toByteArray())))) {
            NpyRecord record = reader.readRecord();
            assertEquals(-7, record.getLong("A"));
            assertEquals(new BigInteger("18446744073709551615"), record.getUnsignedLong("a"));
            assertEquals(1.5f, record.getFloat("e\u0301"));
            assertEquals(-2.5, record.getDouble("\ud83d\ude00"));
            assertEquals(255, record.getLong("quote'\\"));
            assertThrows(IllegalArgumentException.class, () -> record.getFloat("\u00e9"));
        }
    }

    @Test
    void snapshotDefensivelyCopiesSlotsAndRemainsValidAfterReaderFailure() throws IOException {
        NpyStructuredDType dtype = new NpyStructuredDType("[('x','|i1')]",
                List.of(new NpyStructuredField("x", NpyDType.parse("|i1"), 0)), 1);
        long[] slots = {255};
        NpyRecord snapshot = new NpyRecord(dtype, slots);
        slots[0] = 0;
        assertEquals(-1, snapshot.getLong("x"));
        assertThrows(IllegalArgumentException.class, () -> new NpyRecord(dtype, new long[0]));
        ProbeInput input = new ProbeInput(npy("[('x','|i1')]", "(3,)", false, new byte[]{7, 8}));
        NpyStructuredReader reader = NpyReader.openStructured(input);
        NpyRecord first = reader.readRecord();
        assertEquals(8, reader.readRecord().getLong("x"));
        IOException failure = assertThrows(EOFException.class, reader::readRecord);
        assertFailed(reader, input, failure);
        reader.close();
        assertFailed(reader, input, failure);
        assertEquals(7, first.getLong("x"));
    }

    @Test
    void emptyArraysDoNotReadPayloadAndMetadataSurvivesClose() throws IOException {
        ProbeInput input = new ProbeInput(concat(fixture("v1_empty.npy"), new byte[]{99}));
        NpyStructuredReader reader = NpyReader.openStructured(input);
        input.boundary = input.position;
        assertEquals(0, reader.elementCount());
        assertExhausted(reader, input);
        reader.close();
        reader.close();
        assertThrows(IllegalStateException.class, reader::hasNext);
        assertThrows(IllegalStateException.class, reader::readRecord);
        assertMetadata(reader);
        assertFalse(input.closed);
        input.boundary++;
        assertEquals(99, input.read());
    }

    @Test
    void invalidRanksAndPayloadOverflowAreRejectedBeforePayload() throws IOException {
        for (String shape : List.of("()", "(1,1)", "(0,1)", "(1,0,1)", "(9223372036854775807,)")) {
            byte[] data = npy("[('x','<f8')]", shape, false, new byte[]{99});
            ProbeInput input = new ProbeInput(data);
            input.boundary = data.length - 1;
            IOException error = assertThrows(IOException.class, () -> NpyReader.openStructured(input));
            assertTrue(error.getMessage().contains(shape.contains("922") ? "long range" : "rank-one"));
            assertEquals(input.boundary, input.position);
            assertFalse(input.closed);
        }
        byte[] multidimensional = npy("[('x','<f8')]", "(2,3)", false, new byte[]{99});
        assertEquals(List.of(2L, 3L), NpyFormat.readStructuredHeader(new ProbeInput(multidimensional)).shape());
    }

    @Test
    void hugeRecordWidthsAndCountsDoNotAllocateRecordSizedStorage() throws IOException {
        String descriptor = "[('', '|V9223372036854775806'), ('x', '|u1')]";
        for (String shape : List.of("(0,)", "(1,)")) {
            ProbeInput input = new ProbeInput(npy(descriptor, shape, false, new byte[0]));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                assertEquals(Long.MAX_VALUE, reader.dtype().itemWidthBytes());
                if (shape.equals("(0,)")) {
                    assertExhausted(reader, input);
                } else {
                    int calls = input.calls;
                    IOException failure = assertThrows(EOFException.class, reader::readRecord);
                    assertEquals("Truncated NPY payload: expected 9223372036854775807 bytes for an element, received 0",
                            failure.getMessage());
                    assertEquals(calls + 1, input.calls);
                    assertFailed(reader, input, failure);
                }
            }
        }
        try (NpyStructuredReader reader = NpyReader.openStructured(new ProbeInput(
                npy("[('x','|u1')]", "(9223372036854775807,)", false, new byte[]{42})))) {
            assertEquals(Long.MAX_VALUE, reader.elementCount());
            assertEquals(42, reader.readRecord().getLong("x"));
            assertTrue(reader.hasNext());
        }
    }

    @Test
    void truncationAtEveryFieldAndPaddingByteNeverPublishesPartialRecords() throws IOException {
        byte[] firstRecord = paddedRecord();
        for (int offset = 0; offset < firstRecord.length; offset++) {
            byte[] payload = concat(firstRecord, Arrays.copyOf(firstRecord, offset));
            ProbeInput input = new ProbeInput(npy(PADDED, "(2,)", false, payload));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                NpyRecord first = reader.readRecord();
                assertEquals(255, first.getLong("tag"));
                assertTrue(reader.hasNext());
                EOFException failure = assertThrows(EOFException.class, reader::readRecord);
                assertEquals("Truncated NPY payload: expected 40 bytes for an element, received " + offset,
                        failure.getMessage());
                assertFailed(reader, input, failure);
                assertEquals(-1.25, first.getDouble("value"));
                assertEquals(0x1234, first.getLong("code"));
            }
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void transientFailuresAtEveryFieldAndPaddingBytePermanentlyInvalidateReader(int completed) throws IOException {
        byte[] record = paddedRecord();
        for (int offset = 0; offset < record.length; offset++) {
            ProbeInput input = new ProbeInput(npy(PADDED, "(2,)", false, concat(record, record)));
            NpyStructuredReader reader = NpyReader.openStructured(input);
            NpyRecord previous = completed == 1 ? reader.readRecord() : null;
            input.failAt = input.position + offset;
            assertSame(input.failure, assertThrows(IOException.class, reader::readRecord));
            assertTrue(input.failed);
            assertEquals(input.failAt, input.position);
            assertFailed(reader, input, input.failure);
            reader.close();
            assertFailed(reader, input, input.failure);
            if (previous != null) {
                assertEquals(255, previous.getLong("tag"));
                assertEquals(-1.25, previous.getDouble("value"));
            }
            assertFalse(input.closed);
        }
    }

    @Test
    void concatenatedFilesAndExplicitBoundariesArePreserved() throws IOException {
        byte[] first = npy(PADDED, "(1,)", false, paddedRecord());
        byte[] second = npy("[('x','|i1')]", "(1,)", false, new byte[]{-7});
        ProbeInput input = new ProbeInput(concat(first, second));
        input.boundary = first.length - 40;
        NpyStructuredReader reader = NpyReader.openStructured(input);
        int calls = input.calls;
        assertTrue(reader.hasNext());
        assertEquals(calls, input.calls);
        input.boundary = first.length;
        assertEquals(255, reader.readRecord().getLong("tag"));
        assertExhausted(reader, input);
        reader.close();
        input.boundary = first.length + second.length;
        try (NpyStructuredReader next = NpyReader.openStructured(input)) {
            assertEquals(-7, next.readRecord().getLong("x"));
            assertExhausted(next, input);
        }
        assertEquals(first.length + second.length, input.position);
        assertFalse(input.closed);
    }

    @Test
    void shortAndZeroBulkImplementationsAreNeverCalled() throws IOException {
        for (boolean zero : List.of(false, true)) {
            int[] bulkCalls = {0};
            ProbeInput input = new ProbeInput(npy(PADDED, "(1,)", false, paddedRecord())) {
                @Override
                public int read(byte[] destination, int offset, int length) throws IOException {
                    bulkCalls[0]++;
                    if (zero) {
                        return 0;
                    }
                    destination[offset] = (byte) read();
                    return 1;
                }
            };
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                assertEquals(255, reader.readRecord().getLong("tag"));
                assertExhausted(reader, input);
            }
            assertEquals(0, bulkCalls[0]);
        }
    }

    @Test
    void argumentsAndConstructionFailuresPreserveOwnership(@TempDir Path temp) throws IOException {
        ProbeInput untouched = new ProbeInput(new byte[0]);
        assertThrows(NullPointerException.class, () -> NpyReader.openStructured(untouched, null));
        assertThrows(NullPointerException.class, () -> NpyReader.openStructured(TrackingPath.forInput(untouched), null));
        assertEquals(0, untouched.calls);
        assertFalse(untouched.closed);
        assertThrows(NullPointerException.class, () -> NpyReader.openStructured((InputStream) null));
        assertThrows(NullPointerException.class, () -> NpyReader.openStructured((Path) null));
        assertThrows(IOException.class, () -> NpyReader.openStructured(temp.resolve("missing")));
        List<byte[]> invalidInputs = List.of(new byte[]{1},
                npy("[('x','|u1')]", "(1,1)", false, new byte[]{99}),
                npy("[('x','|b1')]", "(1,)", false, new byte[]{99}),
                npy("'<f8'", "(1,)", false, new byte[]{99}));
        for (byte[] bytes : invalidInputs) {
            for (boolean owned : List.of(false, true)) {
                ProbeInput input = new ProbeInput(bytes);
                assertThrows(IOException.class, () -> open(input, owned));
                assertEquals(owned, input.closed);
                assertEquals(owned ? 1 : 0, input.closeCalls);
            }
        }
        byte[] data = npy("[('x','|u1')]", "(1,)", false, new byte[]{99});
        for (int offset = 0; offset < data.length - 1; offset++) {
            ProbeInput input = new ProbeInput(data);
            input.failAt = offset;
            assertSame(input.failure, assertThrows(IOException.class, () -> NpyReader.openStructured(input)));
            assertEquals(offset, input.position);
            assertEquals(offset + 1, input.calls);
            assertFalse(input.closed);
        }
    }

    @Test
    void pathOwnedEarlyCloseDoesNotDrainAndRealPathsWork(@TempDir Path temp) throws IOException {
        byte[] data = npy("[('x','|u1')]", "(2,)", false, new byte[]{7, 8});
        Path path = temp.resolve("structured.npy");
        Files.write(path, data);
        for (NpyReadOptions options : List.of(NpyReadOptions.DEFAULT, new NpyReadOptions(true))) {
            try (NpyStructuredReader reader = NpyReader.openStructured(path, options)) {
                assertEquals(7, reader.readRecord().getLong("x"));
                assertEquals(8, reader.readRecord().getLong("x"));
                assertFalse(reader.hasNext());
            }
        }
        for (boolean owned : List.of(false, true)) {
            ProbeInput input = new ProbeInput(data);
            NpyStructuredReader reader = open(input, owned);
            NpyRecord record = reader.readRecord();
            int calls = input.calls;
            reader.close();
            reader.close();
            assertEquals(calls, input.calls);
            assertEquals(data.length - 1, input.position);
            assertEquals(owned ? 1 : 0, input.closeCalls);
            assertEquals(owned, input.closed);
            assertEquals(7, record.getLong("x"));
            assertThrows(IllegalStateException.class, reader::readRecord);
            assertThrows(IllegalStateException.class, reader::hasNext);
            assertMetadata(reader);
        }
    }

    @Test
    void constructionCleanupSuppressesOnlyDistinctExceptions() {
        for (boolean same : List.of(false, true)) {
            ProbeInput input = new ProbeInput(new byte[0]);
            input.failAt = 0;
            input.closeFailure = same ? input.failure : new IOException("close failed");
            IOException failure = assertThrows(IOException.class, () -> NpyReader.openStructured(TrackingPath.forInput(input)));
            assertSame(input.failure, failure);
            assertEquals(same ? 0 : 1, failure.getSuppressed().length);
            if (!same) {
                assertSame(input.closeFailure, failure.getSuppressed()[0]);
            }
            assertTrue(input.closed);
            assertEquals(1, input.closeCalls);
        }
    }

    @Test
    void closeFailureIsPropagatedAndCloseRemainsIdempotent() throws IOException {
        ProbeInput input = new ProbeInput(npy("[('x','|u1')]", "(0,)", false, new byte[0]));
        input.closeFailure = new IOException("close failed");
        NpyStructuredReader reader = NpyReader.openStructured(TrackingPath.forInput(input));
        int calls = input.calls;
        assertSame(input.closeFailure, assertThrows(IOException.class, reader::close));
        reader.close();
        assertEquals(1, input.closeCalls);
        assertEquals(calls, input.calls);
        assertThrows(IllegalStateException.class, reader::hasNext);
        assertThrows(IllegalStateException.class, reader::readRecord);
        assertMetadata(reader);
    }

    @Test
    void caughtReadFailureDoesNotCauseSelfSuppressionDuringClose() throws IOException {
        ProbeInput input = new ProbeInput(npy("[('x','<i2')]", "(1,)", false, new byte[]{1, 2}));
        NpyStructuredReader reader = NpyReader.openStructured(TrackingPath.forInput(input));
        input.failAt = input.position + 1;
        input.closeFailure = input.failure;
        assertDoesNotThrow(() -> {
            try (reader) {
                assertSame(input.failure, assertThrows(IOException.class, reader::readRecord));
            }
        });
        assertEquals(0, input.failure.getSuppressed().length);
        assertEquals(1, input.closeCalls);
        assertFailed(reader, input, input.failure);
    }

    @Test
    void readAndCloseFailuresAreIdentitySafeWithTryWithResources() throws IOException {
        for (boolean same : List.of(false, true)) {
            ProbeInput input = new ProbeInput(npy("[('x','<i2')]", "(1,)", false, new byte[]{1, 2}));
            NpyStructuredReader reader = NpyReader.openStructured(TrackingPath.forInput(input));
            input.failAt = input.position + 1;
            input.closeFailure = same ? input.failure : new IOException("close failed");
            IOException failure = assertThrows(IOException.class, () -> {
                try (reader) {
                    reader.readRecord();
                }
            });
            assertSame(input.failure, failure);
            assertEquals(same ? 0 : 1, failure.getSuppressed().length);
            if (!same) {
                assertSame(input.closeFailure, failure.getSuppressed()[0]);
            }
            assertEquals(1, input.closeCalls);
            assertFailed(reader, input, failure);
            reader.close();
            assertEquals(1, input.closeCalls);
        }
    }

    private static void assertMixedRow(NpyRecord record, int row) {
        String[] signed = {"signed8", "signed16", "signed32", "signed64"};
        String[] unsigned = {"unsigned8", "unsigned16", "unsigned32", "unsigned64"};
        long[] minima = {Byte.MIN_VALUE, Short.MIN_VALUE, Integer.MIN_VALUE, Long.MIN_VALUE};
        long[] maxima = {Byte.MAX_VALUE, Short.MAX_VALUE, Integer.MAX_VALUE, Long.MAX_VALUE};
        for (int i = 0; i < signed.length; i++) {
            assertEquals(new long[]{minima[i], maxima[i], -1, 0, 1, -2, 42, -42}[row], record.getLong(signed[i]));
            BigInteger high = BigInteger.ONE.shiftLeft((1 << i) * 8 - 1);
            BigInteger max = high.shiftLeft(1).subtract(BigInteger.ONE);
            BigInteger expected = new BigInteger[]{BigInteger.ZERO, high.subtract(BigInteger.ONE), high, max,
                    BigInteger.ONE, max.subtract(BigInteger.ONE), BigInteger.valueOf(42), high.add(BigInteger.ONE)}[row];
            if (i == 3) {
                assertEquals(expected, record.getUnsignedLong(unsigned[i]));
                assertEquals(expected.longValue(), record.getUnsignedLongBits(unsigned[i]));
            } else {
                assertEquals(expected.longValueExact(), record.getLong(unsigned[i]));
            }
        }
        int[] f4 = {0, 0x80000000, 0x3fc00000, 0x7f800000, 0xff800000, 0x7fc12345, 1, 0x7f7fffff};
        long[] f8 = {0, 0x8000000000000000L, 0x3ff8000000000000L, 0x7ff0000000000000L,
                0xfff0000000000000L, 0x7ff8123456789abcL, 1, 0x7fefffffffffffffL};
        assertEquals(f4[row], Float.floatToRawIntBits(record.getFloat("float32")));
        assertEquals(f8[row], Double.doubleToRawLongBits(record.getDouble("float64")));
    }

    private static void assertMetadata(NpyStructuredReader reader) {
        assertNotNull(reader.version());
        assertNotNull(reader.header());
        assertSame(reader.header().dtype(), reader.dtype());
        assertEquals(reader.header().shape(), reader.shape());
        assertEquals(1, reader.rank());
        assertEquals(reader.shape().getFirst().longValue(), reader.elementCount());
        assertEquals(reader.header().fortranOrder(), reader.fortranOrder());
    }

    private static void assertExhausted(NpyStructuredReader reader, ProbeInput input) {
        int calls = input.calls;
        for (int i = 0; i < 2; i++) {
            assertFalse(reader.hasNext());
            assertThrows(NoSuchElementException.class, reader::readRecord);
        }
        assertEquals(calls, input.calls);
    }

    private static void assertFailed(NpyStructuredReader reader, ProbeInput input, IOException failure) {
        int calls = input.calls;
        assertSame(failure, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
        assertSame(failure, assertThrows(IllegalStateException.class, reader::readRecord).getCause());
        assertEquals(calls, input.calls);
        assertMetadata(reader);
    }

    private static NpyStructuredReader open(ProbeInput input, boolean owned) throws IOException {
        return owned ? NpyReader.openStructured(TrackingPath.forInput(input)) : NpyReader.openStructured(input);
    }

    private static byte[] paddedRecord() {
        byte[] bytes = new byte[40];
        Arrays.fill(bytes, (byte) 0xa5);
        bytes[3] = (byte) 255;
        ByteBuffer.wrap(bytes).order(ByteOrder.BIG_ENDIAN).putDouble(16, -1.25);
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).putShort(27, (short) 0x1234);
        return bytes;
    }

    private static byte[] fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredReaderTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return input.readAllBytes();
        }
    }

    private static byte[] npy(String descriptor, String shape, boolean fortran, byte[] payload) {
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': " + (fortran ? "True" : "False")
                + ", 'shape': " + shape + ", }\n").getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.writeBytes(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0});
        output.writeBytes(ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(header.length).array());
        output.writeBytes(header);
        output.writeBytes(payload);
        return output.toByteArray();
    }

    private static byte[] concat(byte[] first, byte[] second) {
        byte[] result = Arrays.copyOf(first, first.length + second.length);
        System.arraycopy(second, 0, result, first.length, second.length);
        return result;
    }

    @FunctionalInterface
    private interface RecordAccess {
        void get(NpyRecord record, String name);
    }

    private static class ProbeInput extends InputStream {
        private final byte[] bytes;
        private final IOException failure = new IOException("transient read failure");
        private IOException closeFailure;
        private int failAt = -1;
        private boolean failed;
        private int boundary = Integer.MAX_VALUE;
        private int position;
        private int calls;
        private int closeCalls;
        private boolean closed;

        private ProbeInput(byte[] bytes) {
            this.bytes = bytes;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (closed) {
                throw new AssertionError("Read after close");
            }
            if (position >= boundary) {
                throw new AssertionError("Read beyond explicitly declared boundary");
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
        public void close() throws IOException {
            closeCalls++;
            closed = true;
            if (closeFailure != null) {
                throw closeFailure;
            }
        }
    }
}
