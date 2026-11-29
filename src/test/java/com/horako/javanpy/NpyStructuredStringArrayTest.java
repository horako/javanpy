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
import java.nio.CharBuffer;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.nio.charset.CharsetEncoder;
import java.nio.charset.CoderResult;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredStringArrayTest {
    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void numpyMixedColumnsPreserveStorageMetadataPaddingAndSnapshots(int version) throws Exception {
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(fixture("v" + version + "_string_columns.npy"));
            NpyStructuredArray array = NpyReader.readStructured(input, new NpyReadOptions(preserve));
            assertEquals(NpyVersion.values()[version - 1], array.version());
            assertSame(array.dtype(), array.header().dtype());
            assertEquals(List.of(3L), array.shape());
            assertEquals(72, array.dtype().itemWidthBytes());
            assertEquals(List.of(2L, 4L, 39L, 48L, 60L, 64L),
                    array.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
            assertArrayEquals(new String[]{"P\u0159\u00edbram", "\ud83d\ude00\0Z", "Brno"},
                    array.field("city").toStringArray());
            assertArrayEquals(new String[]{"\ud83d\ude00", "A\0B", "\u017d"},
                    array.field("unicode_be").toStringArray());
            assertArrayEquals(new long[]{7, -42, 33000}, array.field("population").toLongArray());
            byte[][] shortValues = {{'A', 0}, {'B', 'C'}, {'D', 'E'}};
            byte[][] longValues = {{'K', 0, 'X', 0, 0, 0, 0},
                    Arrays.copyOf("P\u0159\u00ed".getBytes(StandardCharsets.UTF_8), 7),
                    {(byte) 0xff, 'Q', 0, 'R', 0, 0, 0}};
            NpyRecord retained = array.getRecord(0);
            for (int row = 0; row < 3; row++) {
                byte[] shortExpected = trimmed(shortValues[row], preserve);
                byte[] longExpected = trimmed(longValues[row], preserve);
                assertArrayEquals(shortExpected, array.field("short").getBytes(row));
                assertArrayEquals(longExpected, array.field("long").toBytesArray()[row]);
                NpyRecord record = array.getRecord(row);
                assertSame(array.dtype(), record.dtype());
                assertArrayEquals(shortExpected, record.getBytes("short"));
                assertArrayEquals(longExpected, record.getBytes("long"));
                assertEquals(array.field("city").getString(row), record.getString("city"));
                assertEquals(array.field("unicode_be").getString(row), record.getString("unicode_be"));
                assertEquals(array.field("population").getLong(row), record.getLong("population"));
            }
            assertEquals("K\0X" + (preserve ? "\0\0\0\0" : ""),
                    array.field("long").getString(StandardCharsets.US_ASCII, 0));
            assertEquals("P\u0159\u00ed" + (preserve ? "\0\0" : ""),
                    array.field("long").getString(StandardCharsets.UTF_8, 1));
            assertThrows(MalformedInputException.class,
                    () -> array.field("long").getString(StandardCharsets.UTF_8, 2));
            assertThrows(MalformedInputException.class,
                    () -> array.getRecord(2).getString("long", StandardCharsets.UTF_8));
            assertEquals(3, array.elementCount());

            array.field("short").getBytes(0)[0] = '!';
            byte[][] exported = array.field("long").toBytesArray();
            exported[0][0] = '!';
            exported[1] = new byte[0];
            array.field("city").toStringArray()[0] = "changed";
            retained.getBytes("short")[0] = '!';
            retained.getBytes("long")[0] = '!';
            assertArrayEquals(trimmed(shortValues[0], preserve), retained.getBytes("short"));
            assertArrayEquals(trimmed(longValues[0], preserve), array.getRecord(0).getBytes("long"));
            assertEquals("P\u0159\u00edbram", retained.getString("city"));
            assertEquals("P\u0159\u00edbram", array.field("city").getString(0));
            assertEquals(int[].class, internal(array.field("population"), "storage").getClass());
            assertEquals(6, ((byte[]) internal(array.field("short"), "storage")).length);
            assertEquals(21, ((byte[]) internal(array.field("long"), "storage")).length);
            assertEquals(String[].class, internal(array.field("city"), "storage").getClass());
            for (NpyStructuredField field : array.dtype().fields()) {
                NpyArray column = array.field(field.name());
                assertSame(column, array.field(field.name()));
                assertSame(field.dtype(), column.dtype());
                assertEquals(field.dtype().descriptor(), column.header().descr());
                assertEquals(array.version(), column.version());
                assertEquals(array.shape(), column.shape());
                assertEquals(array.fortranOrder(), column.fortranOrder());
                assertSame(internal(array, "strides"), internal(column, "strides"));
            }
            assertEquals(input.data.length, input.position);
            assertEquals(input.position, input.calls);
            assertEquals(0, input.closeCalls);
        }
    }

    @Test
    void columnOwnershipTransferAndUnicodeReuseDoNotCloneWholeColumns() throws Exception {
        byte[] bytes = {'A', 0, 'B', 0};
        String[] strings = {"A", "\ud83d\ude00"};
        long[] strides = {1};
        NpyArray s = NpyArray.fromOwnedColumn(NpyVersion.V1_0, NpyDType.parse("S2"),
                List.of(2L), false, 2, strides, bytes, NpyReadOptions.DEFAULT);
        NpyArray u = NpyArray.fromOwnedColumn(NpyVersion.V1_0, NpyDType.parse("<U1"),
                List.of(2L), false, 2, strides, strings, NpyReadOptions.DEFAULT);
        assertSame(bytes, internal(s, "storage"));
        assertSame(strings, internal(u, "storage"));
        assertSame(strides, internal(s, "strides"));
        assertArrayEquals(new byte[]{'A'}, s.getBytes(0));
        s.toBytesArray()[0][0] = '!';
        u.toStringArray()[0] = "changed";
        assertEquals("A", u.getString(0));
        assertEquals('A', s.getBytes(0)[0]);
        ProbeInput input = new ProbeInput(fixture("v1_string_columns.npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            NpyStructuredArray array = NpyStructuredArray.read(reader);
            String[] column = (String[]) internal(array.field("city"), "storage");
            assertSame(column[2], reader.unicodeValue(1));
            byte[][] staging = (byte[][]) internal(reader, "byteValues");
            assertNotSame(staging[0], internal(array.field("short"), "storage"));
            staging[0][0] = '!';
            assertEquals('D', array.field("short").getBytes(2)[0]);
        }
    }

    @Test
    void snapshotCharsetLimitUsesDeclaredWidthEvenWhenStoredBytesWereTrimmed() throws IOException {
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(fixture("v1_string_columns.npy")));
        Charset expanding = new Charset("test-conservative-expansion", null) {
            @Override public boolean contains(Charset charset) { return false; }
            @Override public CharsetEncoder newEncoder() { throw new UnsupportedOperationException(); }
            @Override public CharsetDecoder newDecoder() {
                return new CharsetDecoder(this, 1, 3_000_000) {
                    @Override protected CoderResult decodeLoop(ByteBuffer input, CharBuffer output) {
                        fail("declared-width check must precede conversion");
                        return CoderResult.UNDERFLOW;
                    }
                };
            }
        };
        assertThrows(IOException.class, () -> array.field("long").getString(expanding, 0));
        NpyRecord record = array.getRecord(0);
        assertArrayEquals(new byte[]{'K', 0, 'X'}, record.getBytes("long"));
        assertThrows(IOException.class, () -> record.getString("long", expanding));
        assertEquals("K\0X", record.getString("long", StandardCharsets.US_ASCII));
        assertThrows(IllegalArgumentException.class, () -> record.getString("city", null));
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void emptyAndZeroByteNumpyArraysRetainTheirDeclaredRecordCounts(int version) throws Exception {
        for (String kind : List.of("empty", "zero")) {
            ProbeInput input = new ProbeInput(fixture("v" + version + "_string_" + kind + ".npy"));
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                int calls = input.calls;
                NpyStructuredArray array = NpyStructuredArray.read(reader);
                assertEquals(kind.equals("zero") ? 3 : 0, array.elementCount());
                if (kind.equals("zero")) {
                    assertEquals(0, array.dtype().itemWidthBytes());
                    assertEquals(0, ((byte[]) internal(array.field("bytes"), "storage")).length);
                    assertEquals(3, array.field("bytes").toBytesArray().length);
                    assertArrayEquals(new String[]{"", "", ""}, array.field("unicode").toStringArray());
                    for (int row = 0; row < 3; row++) {
                        assertArrayEquals(new byte[0], array.getRecord(row).getBytes("bytes"));
                        assertEquals("", array.getRecord(row).getString("unicode"));
                    }
                } else {
                    assertArrayEquals(new String[0], array.field("city").toStringArray());
                    assertArrayEquals(new byte[0][], array.field("country").toBytesArray());
                    assertNoWorkspace(reader);
                    assertThrows(IndexOutOfBoundsException.class, () -> array.getRecord(0));
                }
                assertFalse(reader.hasNext());
                assertEquals(calls, input.calls);
                assertEquals(input.data.length, input.position);
            }
        }
    }

    @Test
    void emptyOversizedStringDescriptorsNeedNoValueWorkspaceOrWidthNarrowing() throws Exception {
        for (String descriptor : List.of("[('s','S9223372036854775807')]",
                "[('u','>U2305843009213693951')]", "[('s','S0'),('u','<U0'),('', '|V9223372036854775807')]")) {
            ProbeInput input = new ProbeInput(npy(descriptor, "(0,)", new byte[]{99}));
            input.boundary = input.data.length - 1;
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                NpyStructuredArray array = NpyStructuredArray.read(reader);
                assertEquals(0, array.elementCount());
                assertNoWorkspace(reader);
                for (NpyStructuredField field : array.dtype().fields()) {
                    NpyArray column = array.field(field.name());
                    if (field.dtype().kind() == NpyDType.Kind.BYTE_STRING) {
                        assertEquals(0, column.toBytesArray().length);
                        assertThrows(IndexOutOfBoundsException.class, () -> column.getBytes(0));
                    } else {
                        assertArrayEquals(new String[0], column.toStringArray());
                    }
                }
                assertEquals(input.boundary, input.position);
                assertEquals(input.position, input.calls);
            }
        }
    }

    @Test
    void aggregateBudgetHasExactSBoundaryAndIncludesAllStringWorkspace() throws IOException {
        long budget = NpyArray.MAX_ALLOCATION_BYTES;
        NpyStructuredDType twoBytes = dtype("[('a','S7'),('b','S9')]");
        long exact = (budget - 192) / 16;
        assertEquals(budget, exact * 16 + 192);
        assertEquals(exact, NpyStructuredArray.checkedLength(twoBytes, exact, 1));
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(twoBytes, exact + 1, 1));
        assertBoundary("[('a','S1')]", 97, 1);
        assertBoundary("[('a','S8')]", 104, 8);
        assertBoundary("[('a','<U0')]", 16736, 104);
        assertBoundary("[('a','<U1')]", 16752, 108);
        assertBoundary("[('a','<U1'),('b','>U3')]", 16864, 224);
        assertBoundary("[('a','S7'),('b','S9'),('u','<U4'),('n','>i2')]", 17024, 138);
        NpyStructuredDType zero = dtype("[('a','S0'),('b','S0')]");
        assertEquals(Integer.MAX_VALUE, NpyStructuredArray.checkedLength(zero, Integer.MAX_VALUE, 1));
        assertEquals(0, NpyStructuredArray.checkedLength(zero, 0, 1));
        assertThrows(IOException.class,
                () -> NpyStructuredArray.checkedLength(zero, (long) Integer.MAX_VALUE + 1, 1));
        assertThrows(IOException.class,
                () -> NpyStructuredArray.checkedLength(dtype("[('s','S2')]"), Integer.MAX_VALUE, 1));
    }

    @Test
    void checkedAggregateArithmeticRejectsOverflowEvenWhenPayloadFitsLong() throws IOException {
        StringBuilder descriptor = new StringBuilder("[");
        for (int i = 0; i < 256; i++) {
            if (i != 0) {
                descriptor.append(',');
            }
            descriptor.append("('u").append(i).append("','<U4194304')");
        }
        NpyStructuredDType dtype = dtype(descriptor.append(']').toString());
        assertEquals(1L << 32, dtype.itemWidthBytes());
        assertDoesNotThrow(() -> Math.multiplyExact(dtype.itemWidthBytes(), Integer.MAX_VALUE));
        IOException error = assertThrows(IOException.class,
                () -> NpyStructuredArray.checkedLength(dtype, Integer.MAX_VALUE, 1));
        assertInstanceOf(ArithmeticException.class, error.getCause());
        assertTrue(error.getMessage().contains("allocation size"));
        for (String type : List.of("S16777217", ">U4194305")) {
            assertThrows(IOException.class,
                    () -> NpyStructuredArray.checkedLength(dtype("[('s','" + type + "')]"), 1, 1));
        }
    }

    @Test
    void allocationRejectionPrecedesPayloadAndRecordWorkspace() throws Exception {
        for (String descriptor : List.of("[('s','S7'),('t','S9')]", "[('u','<U0')]", "[('s','S0')]")) {
            long count = descriptor.contains("S7") ? 16_777_205
                    : descriptor.contains("U0") ? 3_000_000 : (long) Integer.MAX_VALUE + 1;
            ProbeInput input = new ProbeInput(npy(descriptor, "(" + count + ",)", new byte[]{99}));
            input.boundary = input.data.length - 1;
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                int calls = input.calls;
                assertThrows(IOException.class, () -> NpyStructuredArray.read(reader));
                assertNoWorkspace(reader);
                assertEquals(calls, input.calls);
                assertTrue(reader.hasNext());
                assertEquals(input.boundary, input.position);
            }
        }
    }

    @Test
    void allStringAndPaddingTruncationsFailBeforeReturningAnArray() throws IOException {
        byte[] data = fixture("v1_string_columns.npy");
        int header = data.length - 216;
        for (int cut = 0; cut < 72; cut++) {
            ProbeInput input = new ProbeInput(Arrays.copyOf(data, header + 72 + cut));
            EOFException error = assertThrows(EOFException.class, () -> NpyReader.readStructured(input));
            assertEquals("Truncated NPY payload: expected 72 bytes for an element, received " + cut,
                    error.getMessage());
            assertEquals(input.data.length + 1, input.calls);
            assertEquals(0, input.closeCalls);
        }
    }

    @Test
    void transientFailuresAtEveryFieldAndPaddingByteKeepIdentityAndFailedState() throws IOException {
        byte[] data = fixture("v1_string_columns.npy");
        int header = data.length - 216;
        for (int completed = 0; completed < 3; completed++) {
            for (int offset = 0; offset < 72; offset++) {
                ProbeInput input = new ProbeInput(data);
                int failureOffset = header + completed * 72 + offset;
                input.failAt = failureOffset;
                try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                    assertSame(input.failure, assertThrows(IOException.class, () -> NpyStructuredArray.read(reader)));
                    int calls = input.calls;
                    assertSame(input.failure, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
                    assertSame(input.failure, assertThrows(IllegalStateException.class, reader::readRecord).getCause());
                    assertSame(reader.dtype(), reader.header().dtype());
                    assertEquals(calls, input.calls);
                    assertEquals(failureOffset, input.position);
                    assertEquals(failureOffset + 1, calls);
                }
                assertEquals(Byte.toUnsignedInt(data[failureOffset]), input.read());
                assertEquals(0, input.closeCalls);
            }
        }
    }

    @Test
    void invalidUnicodeCannotPublishPartialColumnsOrReadFollowingFields() throws IOException {
        byte[] data = npy("[('s','S2'),('u','>U1'),('t','S2')]", "(2,)",
                new byte[]{'A', 0, 0, 1, (byte) 0xf6, 0, 'B', 0,
                        'C', 0, 0, 0, (byte) 0xd8, 0, 'D', 0});
        ProbeInput input = new ProbeInput(data);
        input.boundary = data.length - 2;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            IOException error = assertThrows(IOException.class, () -> NpyStructuredArray.read(reader));
            assertTrue(error.getMessage().contains("Invalid Unicode scalar 0xd800"));
            assertEquals(input.boundary, input.position);
            int calls = input.calls;
            assertSame(error, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
            assertEquals(calls, input.calls);
        }
    }

    @Test
    void inputOwnershipAndReadCloseSuppressionAreIdentitySafeOnEveryEagerExit() throws IOException {
        byte[] data = fixture("v1_string_columns.npy");
        for (boolean owned : List.of(false, true)) {
            for (String close : List.of("none", "same", "distinct")) {
                for (boolean headerFailure : List.of(false, true)) {
                    ProbeInput input = new ProbeInput(data);
                    input.closeFailure = close.equals("same") ? input.failure
                            : close.equals("distinct") ? new IOException("close failed") : null;
                    int failureOffset = headerFailure ? 1 : data.length - 216 + 7;
                    input.failAt = failureOffset;
                    IOException error = assertThrows(IOException.class, () -> {
                        if (owned) {
                            NpyReader.readStructured(TrackingPath.forInput(input));
                        } else {
                            NpyReader.readStructured(input);
                        }
                    });
                    assertSame(input.failure, error);
                    assertArrayEquals(owned && close.equals("distinct") ? new Throwable[]{input.closeFailure}
                            : new Throwable[0], error.getSuppressed());
                    assertEquals(owned ? 1 : 0, input.closeCalls);
                    assertEquals(failureOffset, input.position);
                    assertEquals(failureOffset + 1, input.calls);
                }
            }
        }
        for (boolean preserve : List.of(false, true)) {
            ProbeInput input = new ProbeInput(data);
            NpyStructuredArray array = NpyReader.readStructured(TrackingPath.forInput(input), new NpyReadOptions(preserve));
            assertEquals(1, input.closeCalls);
            assertEquals(preserve ? 2 : 1, array.field("short").getBytes(0).length);
            assertEquals(data.length, input.position);
        }
        ProbeInput rejected = new ProbeInput(npy("[('s','S0')]", "(9223372036854775807,)", new byte[]{99}));
        rejected.closeFailure = new IOException("close rejected");
        IOException error = assertThrows(IOException.class,
                () -> NpyReader.readStructured(TrackingPath.forInput(rejected)));
        assertNotSame(rejected.closeFailure, error);
        assertArrayEquals(new Throwable[]{rejected.closeFailure}, error.getSuppressed());
        assertEquals(rejected.data.length - 1, rejected.position);
        assertEquals(1, rejected.closeCalls);
        ProbeInput success = new ProbeInput(data);
        success.closeFailure = new IOException("close successful load");
        assertSame(success.closeFailure, assertThrows(IOException.class,
                () -> NpyReader.readStructured(TrackingPath.forInput(success))));
        assertEquals(data.length, success.position);
        assertEquals(1, success.closeCalls);
    }

    @Test
    void exactBoundariesAllowConcatenationAndFortranMetadataIsPreserved() throws IOException {
        byte[] data = fixture("v1_string_columns.npy");
        byte[] zero = fixture("v3_string_zero.npy");
        byte[] scalar = npy("'|i1'", "(1,)", new byte[]{99});
        ProbeInput input = new ProbeInput(concat(data, zero, scalar));
        input.boundary = data.length;
        assertEquals(3, NpyReader.readStructured(input).elementCount());
        input.boundary += zero.length;
        assertEquals(3, NpyReader.readStructured(input).elementCount());
        input.boundary += scalar.length;
        assertEquals(99, NpyReader.read(input).getLong(0));
        assertEquals(input.data.length, input.position);
        assertEquals(input.position, input.calls);
        assertEquals(0, input.closeCalls);
        byte[] header = ("{'descr': [('s','S1'),('u','<U1')], 'fortran_order': True, 'shape': (1,), }\n")
                .getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        out.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                (byte) header.length, (byte) (header.length >>> 8)});
        out.write(header);
        out.write(new byte[]{'A', 'B', 0, 0, 0});
        NpyStructuredArray array = NpyReader.readStructured(new ByteArrayInputStream(out.toByteArray()));
        assertTrue(array.fortranOrder());
        assertTrue(array.field("s").fortranOrder());
        assertEquals("A", array.getRecord(0).getString("s", StandardCharsets.US_ASCII));
        assertEquals("B", array.field("u").getString(0));
        assertThrows(NullPointerException.class, () -> array.getRecord((long[]) null));
        assertThrows(IllegalArgumentException.class, () -> array.getRecord(0, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> array.getRecord(-1));
        assertThrows(IllegalArgumentException.class, () -> array.field("u").getBytes((long[]) null));
        assertThrows(NullPointerException.class, () -> array.field(null));
        assertThrows(IllegalArgumentException.class, () -> array.field("missing"));
    }

    private static void assertBoundary(String descriptor, long fixed, long perRecord) throws IOException {
        NpyStructuredDType dtype = dtype(descriptor);
        long maximum = (NpyArray.MAX_ALLOCATION_BYTES - fixed) / perRecord;
        assertEquals(maximum, NpyStructuredArray.checkedLength(dtype, maximum, 1), descriptor);
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(dtype, maximum + 1, 1), descriptor);
    }

    private static NpyStructuredDType dtype(String descriptor) throws IOException {
        return NpyFormat.readStructuredHeader(new ByteArrayInputStream(npy(descriptor, "(0,)", new byte[0]))).dtype();
    }

    private static byte[] trimmed(byte[] bytes, boolean preserve) {
        int length = bytes.length;
        if (!preserve) {
            while (length > 0 && bytes[length - 1] == 0) {
                length--;
            }
        }
        return Arrays.copyOf(bytes, length);
    }

    private static Object internal(Object object, String name) throws ReflectiveOperationException {
        var field = object.getClass().getDeclaredField(name);
        field.setAccessible(true);
        return field.get(object);
    }

    private static void assertNoWorkspace(NpyStructuredReader reader) throws ReflectiveOperationException {
        for (String name : List.of("values", "scratch", "byteValues", "stringValues")) {
            assertNull(internal(reader, name), name);
        }
    }

    private static byte[] fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredStringArrayTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return input.readAllBytes();
        }
    }

    private static byte[] npy(String descriptor, String shape, byte[] payload) throws IOException {
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': False, 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0});
        for (int i = 0; i < 4; i++) {
            output.write(header.length >>> (i * 8));
        }
        output.write(header);
        output.write(payload);
        return output.toByteArray();
    }

    private static byte[] concat(byte[]... parts) throws IOException {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        for (byte[] part : parts) {
            output.write(part);
        }
        return output.toByteArray();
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
            assertTrue(position < boundary, "read past boundary");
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
