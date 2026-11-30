package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.function.Consumer;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredArrayTest {
    private static final String PADDED = "[('', '|V3'), ('tag', '|u1'), ('', '|V12'), "
            + "('value', '>f8'), ('', '|V3'), ('code', '<u2'), ('', '|V11')]";

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void calibrationColumnsAndEveryRecordMatchFixtures(int version) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v" + version + "_calibration.npy"));
        NpyStructuredArray array = NpyReader.readStructured(input);
        assertEquals(NpyVersion.values()[version - 1], array.version());
        assertSame(array.dtype(), array.header().dtype());
        assertEquals(List.of(2001L), array.shape());
        assertEquals(1, array.rank());
        assertEquals(2001, array.elementCount());
        assertFalse(array.fortranOrder());
        assertEquals(16, array.dtype().itemWidthBytes());
        assertEquals(0, array.dtype().field("xp").offsetBytes());
        assertEquals(8, array.dtype().field("fp").offsetBytes());
        double[] xp = array.field("xp").toDoubleArray();
        double[] fp = array.field("fp").toDoubleArray();
        assertEquals(2001, xp.length);
        assertEquals(2001, fp.length);
        int calls = input.calls;
        for (int i = 0; i < xp.length; i++) {
            double expected = i / 2000.0;
            assertEquals(expected, xp[i]);
            assertEquals(expected * expected, fp[i]);
            NpyRecord record = array.getRecord(i);
            assertSame(array.dtype(), record.dtype());
            assertEquals(xp[i], record.getDouble("xp"));
            assertEquals(fp[i], record.getDouble("fp"));
        }
        assertEquals(calls, input.calls);
        assertEquals(input.bytes.length, input.position);
        assertFalse(input.closed);
        assertSame(array.field("xp"), array.field("xp"));
        assertNotSame(xp, array.field("xp").toDoubleArray());
        xp[0] = 77;
        fp[0] = 88;
        assertEquals(0, array.getRecord(0).getDouble("xp"));
        assertEquals(0, array.field("fp").getDouble(0));
    }

    @ParameterizedTest
    @ValueSource(strings = {"mixed", "le", "be"})
    void nativeColumnsPreserveAllIntegerAndFloatingPointBits(String order) throws Exception {
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(fixture("v1_stream_" + order + ".npy")),
                new NpyReadOptions(true));
        String[] signed = {"signed8", "signed16", "signed32", "signed64"};
        String[] unsigned = {"unsigned8", "unsigned16", "unsigned32", "unsigned64"};
        Class<?>[] backingTypes = {byte[].class, short[].class, int[].class, long[].class};
        for (int field = 0; field < signed.length; field++) {
            NpyArray signedColumn = array.field(signed[field]);
            NpyArray unsignedColumn = array.field(unsigned[field]);
            assertEquals(backingTypes[field], internal(signedColumn, "storage").getClass());
            assertEquals(backingTypes[field], internal(unsignedColumn, "storage").getClass());
            assertSame(internal(array, "strides"), internal(signedColumn, "strides"));
            assertSame(internal(array, "strides"), internal(unsignedColumn, "strides"));
            BigInteger high = BigInteger.ONE.shiftLeft((1 << field) * 8 - 1);
            BigInteger maximum = high.shiftLeft(1).subtract(BigInteger.ONE);
            long[] signedValues = {high.negate().longValueExact(), high.subtract(BigInteger.ONE).longValueExact(),
                    -1, 0, 1, -2, 42, -42};
            BigInteger[] unsignedValues = {BigInteger.ZERO, high.subtract(BigInteger.ONE), high, maximum,
                    BigInteger.ONE, maximum.subtract(BigInteger.ONE), BigInteger.valueOf(42), high.add(BigInteger.ONE)};
            assertArrayEquals(signedValues, signedColumn.toLongArray());
            for (int row = 0; row < 8; row++) {
                assertEquals(signedValues[row], signedColumn.getLong(row));
                assertEquals(signedValues[row], array.getRecord(row).getLong(signed[field]));
                if (field == 3) {
                    assertEquals(unsignedValues[row], unsignedColumn.getUnsignedLong(row));
                    assertEquals(unsignedValues[row].longValue(), unsignedColumn.getUnsignedLongBits(row));
                    assertEquals(unsignedValues[row], array.getRecord(row).getUnsignedLong(unsigned[field]));
                    assertEquals(unsignedValues[row].longValue(), array.getRecord(row).getUnsignedLongBits(unsigned[field]));
                    assertEquals(unsignedValues[row].longValue(), unsignedColumn.toUnsignedLongBitsArray()[row]);
                } else {
                    assertEquals(unsignedValues[row].longValueExact(), unsignedColumn.getLong(row));
                    assertEquals(unsignedValues[row].longValueExact(), unsignedColumn.toLongArray()[row]);
                    assertEquals(unsignedValues[row].longValueExact(), array.getRecord(row).getLong(unsigned[field]));
                }
            }
        }
        assertEquals(float[].class, internal(array.field("float32"), "storage").getClass());
        assertEquals(double[].class, internal(array.field("float64"), "storage").getClass());
        int[] f4 = {0, 0x80000000, 0x3fc00000, 0x7f800000, 0xff800000, 0x7fc12345, 1, 0x7f7fffff};
        long[] f8 = {0, Long.MIN_VALUE, 0x3ff8000000000000L, 0x7ff0000000000000L,
                0xfff0000000000000L, 0x7ff8123456789abcL, 1, 0x7fefffffffffffffL};
        for (int row = 0; row < 8; row++) {
            assertEquals(f4[row], Float.floatToRawIntBits(array.field("float32").getFloat(row)));
            assertEquals(f4[row], Float.floatToRawIntBits(array.field("float32").toFloatArray()[row]));
            assertEquals(f4[row], Float.floatToRawIntBits(array.getRecord(row).getFloat("float32")));
            assertEquals(f8[row], Double.doubleToRawLongBits(array.field("float64").getDouble(row)));
            assertEquals(f8[row], Double.doubleToRawLongBits(array.field("float64").toDoubleArray()[row]));
            assertEquals(f8[row], Double.doubleToRawLongBits(array.getRecord(row).getDouble("float64")));
        }
    }

    @Test
    void columnOwnershipTransferDoesNotCloneAndScalarIntegerStorageIsUnchanged() throws Exception {
        byte[] owned = {(byte) 255};
        long[] strides = {1};
        NpyArray column = NpyArray.fromOwnedColumn(NpyVersion.V1_0, NpyDType.parse("|u1"),
                List.of(1L), false, 1, strides, owned, NpyReadOptions.DEFAULT);
        assertSame(owned, internal(column, "storage"));
        assertSame(strides, internal(column, "strides"));
        assertEquals(255, column.getLong(0));
        column.toLongArray()[0] = 0;
        assertEquals(255, column.getLong(0));
        byte[] scalar = npy("'|u1'", "(1,)", false, new byte[]{(byte) 255});
        NpyArray scalarArray = NpyReader.read(new ProbeInput(scalar));
        assertEquals(long[].class, internal(scalarArray, "storage").getClass());
        assertEquals(255, scalarArray.getLong(0));
        assertEquals(Integer.MAX_VALUE,
                NpyArray.checkedLength(NpyDType.parse("|u1"), Integer.MAX_VALUE, 1));
    }

    @Test
    void fieldMetadataIsDerivedAndParentStructuredHeaderIsPreserved() throws IOException {
        ProbeInput input = new ProbeInput(npy("[('x','>u2'),('y','<f4')]", "(2,)", true,
                new byte[]{0, 7, 0, 0, (byte) 0xc0, 0x3f, 0, 8, 0, 0, 0x20, 0x40}));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            NpyStructuredArray array = NpyStructuredArray.read(reader);
            assertSame(reader.header(), array.header());
            assertSame(reader.dtype(), array.dtype());
            assertEquals("[('x','>u2'),('y','<f4')]", array.header().descr());
            assertTrue(array.fortranOrder());
            for (NpyStructuredField field : array.dtype().fields()) {
                NpyArray column = array.field(field.name());
                assertSame(column, array.field(field.name()));
                assertSame(field.dtype(), column.dtype());
                assertEquals(array.version(), column.version());
                assertEquals(field.dtype().descriptor(), column.header().descr());
                assertFalse(column.header().descr().startsWith("["));
                assertEquals(array.shape(), column.shape());
                assertEquals(array.rank(), column.rank());
                assertEquals(array.elementCount(), column.elementCount());
                assertEquals(array.fortranOrder(), column.fortranOrder());
            }
            assertFalse(reader.hasNext());
            assertEquals(7, array.getRecord(0).getLong("x"));
            assertEquals(2.5f, array.getRecord(1).getFloat("y"));
        }
    }

    @Test
    void exportsAndExplicitSnapshotsRemainIndependentAndTypeChecksPrecedeIndices() throws IOException {
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(fixture("v1_stream_mixed.npy")));
        NpyRecord before = array.getRecord(0);
        for (NpyStructuredField field : array.dtype().fields()) {
            NpyArray column = array.field(field.name());
            NpyDType dtype = field.dtype();
            if (dtype.kind() == NpyDType.Kind.SIGNED_INTEGER
                    || (dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER && dtype.itemWidthBytes() < 8)) {
                long original = column.getLong(0);
                column.toLongArray()[0] = 123;
                assertEquals(original, column.getLong(0));
                assertThrows(IllegalArgumentException.class, () -> column.getDouble((long[]) null));
                assertThrows(IllegalArgumentException.class, column::toFloatArray);
            } else if (dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER) {
                column.toUnsignedLongBitsArray()[0] = -1;
                assertEquals(BigInteger.ZERO, column.getUnsignedLong(0));
                assertThrows(IllegalArgumentException.class, () -> column.getLong((long[]) null));
                assertThrows(IllegalArgumentException.class, column::toLongArray);
            } else if (dtype.itemWidthBytes() == 4) {
                column.toFloatArray()[0] = 123;
                assertEquals(0, column.getFloat(0));
                assertThrows(IllegalArgumentException.class, () -> column.getLong((long[]) null));
            } else {
                column.toDoubleArray()[0] = 123;
                assertEquals(0, column.getDouble(0));
                assertThrows(IllegalArgumentException.class, () -> column.getFloat((long[]) null));
            }
        }
        array.getRecord(7);
        assertNotSame(before, array.getRecord(0));
        assertEquals(-128, before.getLong("signed8"));
        assertEquals(BigInteger.ZERO, before.getUnsignedLong("unsigned64"));
        assertThrows(NullPointerException.class, () -> array.field(null));
        for (String name : List.of("Signed8", "signed8 ", "missing", "")) {
            assertThrows(IllegalArgumentException.class, () -> array.field(name));
        }
    }

    @Test
    void coordinateErrorsMatchScalarArraySemantics() throws IOException {
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(fixture("v1_stream_mixed.npy")));
        assertThrows(NullPointerException.class, () -> array.getRecord((long[]) null));
        assertThrows(IllegalArgumentException.class, array::getRecord);
        assertThrows(IllegalArgumentException.class, () -> array.getRecord(0, 0));
        for (long index : new long[]{-1, 8, Long.MIN_VALUE, Long.MAX_VALUE}) {
            assertThrows(IndexOutOfBoundsException.class, () -> array.getRecord(index));
            assertThrows(IndexOutOfBoundsException.class, () -> array.field("signed8").getLong(index));
        }
        long[] indices = {1};
        NpyRecord snapshot = array.getRecord(indices);
        indices[0] = -1;
        assertEquals(127, snapshot.getLong("signed8"));
        assertEquals(127, array.getRecord(1).getLong("signed8"));
    }

    @ParameterizedTest
    @ValueSource(strings = {"offsets", "aligned"})
    void paddedFixturesConsumeWholeRecordsWithoutRetainingPadding(String layout) throws IOException {
        ProbeInput input = new ProbeInput(fixture("v1_stream_" + layout + ".npy"));
        input.boundary = input.bytes.length;
        NpyStructuredArray array = NpyReader.readStructured(input);
        assertArrayEquals(new long[]{7, 255}, array.field("tag").toLongArray());
        assertArrayEquals(new double[]{-1.25, 3.5}, array.field("value").toDoubleArray());
        assertArrayEquals(new long[]{65535, 0x1234}, array.field("code").toLongArray());
        assertEquals(input.bytes.length, input.position);
        assertEquals(input.bytes.length, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void emptyArraysHaveNativeEmptyColumnsAndNoDecoderWorkspace() throws Exception {
        byte[] data = npy("[('x','|u1'),('y','>f8')]", "(0,)", false, new byte[]{99});
        ProbeInput input = new ProbeInput(data);
        input.boundary = data.length - 1;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertNull(internal(reader, "values"));
            assertNull(internal(reader, "scratch"));
            NpyStructuredArray array = NpyStructuredArray.read(reader);
            assertNull(internal(reader, "values"));
            assertNull(internal(reader, "scratch"));
            assertEquals(0, array.elementCount());
            assertEquals(List.of(0L), array.shape());
            assertEquals(byte[].class, internal(array.field("x"), "storage").getClass());
            assertArrayEquals(new long[0], array.field("x").toLongArray());
            assertArrayEquals(new double[0], array.field("y").toDoubleArray());
            assertThrows(IndexOutOfBoundsException.class, () -> array.getRecord(0));
            assertEquals(input.boundary, input.position);
            input.boundary++;
            assertEquals(99, input.read());
        }
    }

    @Test
    void aggregateBudgetIncludesNativeWidthsSharedStridesAndWorkspaceWithoutAllocating() throws IOException {
        long budget = 256L * 1024 * 1024;
        NpyReadOptions options = new NpyReadOptions(false, budget);
        for (String format : List.of("|i1", "|u1", "<i2", ">u2", "<i4", ">u4", "<i8", ">u8", "<f4", ">f8")) {
            NpyStructuredDType dtype = dtype("[('x','" + format + "')]");
            long maximum = (budget - 8 - 16) / dtype.itemWidthBytes();
            assertEquals(maximum, NpyStructuredArray.checkedLength(dtype, maximum, 1, options));
            assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(dtype, maximum + 1, 1, options));
        }
        NpyStructuredDType twoBytes = dtype("[('a','|u1'),('b','|u1')]");
        long exactBoundary = (budget - 8 - 24) / 2;
        assertEquals(budget, exactBoundary * 2 + 8 + 24);
        assertEquals(exactBoundary, NpyStructuredArray.checkedLength(twoBytes, exactBoundary, 1, options));
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(twoBytes, exactBoundary + 1, 1, options));
        NpyStructuredDType twoLongs = dtype("[('a','<i8'),('b','>u8')]");
        assertEquals(20_000_000, NpyArray.checkedLength(NpyDType.parse("<i8"), 20_000_000, 1));
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(twoLongs, 20_000_000, 1, options));
        NpyStructuredDType mixed = dtype("[('a','|u1'),('b','>u2'),('c','<i4'),('d','>f8')]");
        long maxMixed = (budget - 8 - (4 * 8 + 8)) / 15;
        assertEquals(maxMixed, NpyStructuredArray.checkedLength(mixed, maxMixed, 1, options));
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(mixed, maxMixed + 1, 1, options));
    }

    @Test
    void allocationRanksCapacityAndOverflowFailBeforePayloadOrWorkspace() throws Exception {
        for (String shape : List.of("()", "(1,1)", "(0,1)", "(9223372036854775807,)",
                "(2147483648,)", "(20000000,)")) {
            byte[] data = npy("[('a','<i8'),('b','>u8')]", shape, false, new byte[]{99});
            ProbeInput input = new ProbeInput(data);
            input.boundary = data.length - 1;
            IOException error = assertThrows(IOException.class,
                    () -> NpyReader.readStructured(input, new NpyReadOptions(false, 256L * 1024 * 1024)));
            assertNotNull(error.getMessage());
            assertEquals(input.boundary, input.position);
            assertFalse(input.closed);
        }
        byte[] tooLarge = npy("[('a','|u1'),('b','|u1')]", "(134217713,)", false, new byte[]{99});
        ProbeInput input = new ProbeInput(tooLarge);
        try (NpyStructuredReader reader = NpyReader.openStructured(input,
                new NpyReadOptions(false, 256L * 1024 * 1024))) {
            int calls = input.calls;
            assertThrows(IOException.class, () -> NpyStructuredArray.read(reader));
            assertNull(internal(reader, "values"));
            assertNull(internal(reader, "scratch"));
            assertEquals(calls, input.calls);
        }
        NpyStructuredDType dtype = dtype("[('x','|u1')]");
        for (int rank : List.of(-1, 0, 2, Integer.MAX_VALUE)) {
            assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(dtype, 0, rank));
        }
        for (long count : new long[]{-1, 1L + Integer.MAX_VALUE, Long.MAX_VALUE}) {
            assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(dtype, count, 1));
        }
        NpyStructuredDType wide = dtype("[('', '|V9223372036854775806'),('x','|u1')]");
        assertEquals(0, NpyStructuredArray.checkedLength(wide, 0, 1));
        assertEquals(1, NpyStructuredArray.checkedLength(wide, 1, 1));
        assertThrows(IOException.class, () -> NpyStructuredArray.checkedLength(wide, 2, 1));
    }

    @Test
    void paddingIsExcludedFromColumnBudgetButStillMustBeRead() throws IOException {
        String descriptor = "[('', '|V9223372036854775806'),('x','|u1')]";
        ProbeInput empty = new ProbeInput(npy(descriptor, "(0,)", false, new byte[0]));
        assertArrayEquals(new long[0], NpyReader.readStructured(empty).field("x").toLongArray());
        ProbeInput truncated = new ProbeInput(npy(descriptor, "(1,)", false, new byte[0]));
        int headerLength = truncated.bytes.length;
        EOFException failure = assertThrows(EOFException.class, () -> NpyReader.readStructured(truncated));
        assertEquals("Truncated NPY payload: expected 9223372036854775807 bytes for an element, received 0",
                failure.getMessage());
        assertEquals(headerLength + 1, truncated.calls);
        assertFalse(truncated.closed);
    }

    @Test
    void truncationAtEveryRecordByteFailsWithoutPublishingAnArray() throws IOException {
        byte[] record = paddedRecord();
        for (int offset = 0; offset < record.length; offset++) {
            ProbeInput input = new ProbeInput(npy(PADDED, "(2,)", false,
                    concat(record, Arrays.copyOf(record, offset))));
            EOFException error = assertThrows(EOFException.class, () -> NpyReader.readStructured(input));
            assertEquals("Truncated NPY payload: expected 40 bytes for an element, received " + offset,
                    error.getMessage());
            assertEquals(input.bytes.length + 1, input.calls);
            assertFalse(input.closed);
        }
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void transientFailuresStopImmediatelyAndRetainOriginalIdentity(int completedRecords) throws IOException {
        byte[] record = paddedRecord();
        byte[] data = npy(PADDED, "(2,)", false, concat(record, record));
        int start = data.length - 80;
        for (int offset = 0; offset < record.length; offset++) {
            ProbeInput input = new ProbeInput(data);
            input.failAt = start + completedRecords * 40 + offset;
            assertSame(input.failure, assertThrows(IOException.class, () -> NpyReader.readStructured(input)));
            assertTrue(input.failed);
            assertEquals(input.failAt, input.position);
            assertEquals(input.failAt + 1, input.calls);
            assertFalse(input.closed);
        }
    }

    @Test
    void exactBoundariesAllowConcatenatedFilesAndNoHiddenStreamOperations() throws IOException {
        byte[] first = npy(PADDED, "(1,)", false, paddedRecord());
        byte[] second = npy("[('x','|u1')]", "(1,)", false, new byte[]{42});
        ProbeInput input = new ProbeInput(concat(concat(first, second), new byte[]{99}));
        input.boundary = first.length;
        NpyStructuredArray array = NpyReader.readStructured(input);
        assertEquals(-1.25, array.field("value").getDouble(0));
        assertEquals(first.length, input.position);
        input.boundary += second.length;
        assertEquals(42, NpyReader.readStructured(input).getRecord(0).getLong("x"));
        assertEquals(first.length + second.length, input.position);
        input.boundary++;
        assertEquals(99, input.read());
        assertFalse(input.closed);
    }

    @Test
    void namesAreExactIncludingSupplementaryAndNonNormalizedUnicode() throws IOException {
        String descriptor = "[('A','|u1'),('a','|u1'),('e\\u0301','|u1'),('\\U0001f600','|u1')]";
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(
                npy(descriptor, "(1,)", false, new byte[]{1, 2, 3, 4})));
        assertEquals(1, array.field("A").getLong(0));
        assertEquals(2, array.field("a").getLong(0));
        assertEquals(3, array.field("e\u0301").getLong(0));
        assertEquals(4, array.field("\ud83d\ude00").getLong(0));
        assertEquals(4, array.getRecord(0).getLong("\ud83d\ude00"));
        assertThrows(IllegalArgumentException.class, () -> array.field("\u00e9"));
    }

    @Test
    void nativeOrderColumnsUseTheSameDecoderAsStreaming() throws IOException {
        byte[] payload = ByteBuffer.allocate(16).order(ByteOrder.nativeOrder())
                .putLong(Long.MIN_VALUE).putDouble(-2.5).array();
        NpyStructuredArray array = NpyReader.readStructured(new ProbeInput(
                npy("[('i','=i8'),('d','=f8')]", "(1,)", false, payload)));
        assertEquals(Long.MIN_VALUE, array.field("i").getLong(0));
        assertEquals(-2.5, array.field("d").getDouble(0));
    }

    @Test
    void allEagerPathExitsCloseExactlyOnceAndCallersStayOpen(@TempDir Path temp) throws IOException {
        byte[] data = npy("[('x','|u1')]", "(1,)", false, new byte[]{42});
        Path path = temp.resolve("structured.npy");
        Files.write(path, data);
        assertEquals(42, NpyReader.readStructured(path).field("x").getLong(0));
        assertEquals(42, NpyReader.readStructured(path, new NpyReadOptions(true)).field("x").getLong(0));
        for (byte[] bytes : List.of(data, new byte[]{1},
                npy("[('x','|u1')]", "(2,)", false, new byte[]{42}),
                npy("[('x','|u1')]", "(2147483648,)", false, new byte[]{42}))) {
            for (boolean owned : List.of(false, true)) {
                ProbeInput input = new ProbeInput(bytes);
                if (bytes == data) {
                    assertEquals(42, read(input, owned).field("x").getLong(0));
                } else {
                    assertThrows(IOException.class, () -> read(input, owned));
                }
                assertEquals(owned, input.closed);
                assertEquals(owned ? 1 : 0, input.closeCalls);
            }
        }
    }

    @Test
    void readAndCloseFailuresUseIdentitySafePathCleanup() throws IOException {
        byte[] data = npy("[('x','<i2')]", "(1,)", false, new byte[]{1, 2});
        for (int failAt : new int[]{0, data.length - 1}) {
            for (boolean same : List.of(false, true)) {
                ProbeInput input = new ProbeInput(data);
                input.failAt = failAt;
                input.closeFailure = same ? input.failure : new IOException("close failed");
                IOException failure = assertThrows(IOException.class,
                        () -> NpyReader.readStructured(TrackingPath.forInput(input)));
                assertSame(input.failure, failure);
                assertEquals(same ? 0 : 1, failure.getSuppressed().length);
                if (!same) {
                    assertSame(input.closeFailure, failure.getSuppressed()[0]);
                }
                assertEquals(failAt + 1, input.calls);
                assertEquals(1, input.closeCalls);
                assertTrue(input.closed);
            }
        }
        ProbeInput success = new ProbeInput(data);
        success.closeFailure = new IOException("close failed");
        assertSame(success.closeFailure, assertThrows(IOException.class,
                () -> NpyReader.readStructured(TrackingPath.forInput(success))));
        assertEquals(data.length, success.calls);
        assertEquals(1, success.closeCalls);
    }

    @Test
    void nullArgumentsAreRejectedBeforeOpeningOrReading() {
        ProbeInput input = new ProbeInput(new byte[0]);
        List<Consumer<NpyReadOptions>> calls = List.of(
                options -> assertThrows(NullPointerException.class, () -> NpyReader.readStructured(input, options)),
                options -> assertThrows(NullPointerException.class,
                        () -> NpyReader.readStructured(TrackingPath.forInput(input), options)));
        calls.forEach(call -> call.accept(null));
        assertEquals(0, input.calls);
        assertEquals(0, input.closeCalls);
        assertThrows(NullPointerException.class, () -> NpyReader.readStructured((InputStream) null));
        assertThrows(NullPointerException.class, () -> NpyReader.readStructured((Path) null));
    }

    private static NpyStructuredArray read(ProbeInput input, boolean owned) throws IOException {
        return owned ? NpyReader.readStructured(TrackingPath.forInput(input)) : NpyReader.readStructured(input);
    }

    private static Object internal(Object object, String name) throws ReflectiveOperationException {
        Field field = object.getClass().getDeclaredField(name);
        field.setAccessible(true);
        return field.get(object);
    }

    private static NpyStructuredDType dtype(String descriptor) throws IOException {
        return NpyFormat.readStructuredHeader(new ProbeInput(npy(descriptor, "(0,)", false, new byte[0]))).dtype();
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
        try (InputStream input = NpyStructuredArrayTest.class.getResourceAsStream(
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

    private static final class ProbeInput extends InputStream {
        private final byte[] bytes;
        private final IOException failure = new IOException("transient read failure");
        private int failAt = -1;
        private boolean failed;
        private int position;
        private int calls;
        private int closeCalls;
        private boolean closed;
        private int boundary = Integer.MAX_VALUE;
        private IOException closeFailure;

        private ProbeInput(byte[] bytes) { this.bytes = bytes; }

        @Override
        public int read() throws IOException {
            calls++;
            if (closed) {
                throw new AssertionError("Read after close");
            }
            if (position >= boundary) {
                throw new AssertionError("Read beyond declared payload boundary");
            }
            if (position == failAt && !failed) {
                failed = true;
                throw failure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
        }

        @Override public long skip(long count) { throw new AssertionError("Seeking is not allowed"); }
        @Override public void mark(int limit) { throw new AssertionError("Mark is not allowed"); }
        @Override public void reset() { throw new AssertionError("Reset is not allowed"); }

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
