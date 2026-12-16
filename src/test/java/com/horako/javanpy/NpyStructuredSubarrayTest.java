package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.NoSuchElementException;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredSubarrayTest {
    @Test
    void readsAllThreeIssueLayoutsAcrossNpyVersions() throws IOException {
        NpyStructuredDType shows = fixtureHeader("v1_subarray_shows.npy").dtype();
        assertEquals(588, shows.itemWidthBytes());
        assertEquals(List.of("show_id", "content_id", "embedding"), names(shows));
        assertField(shows, "show_id", "<i4", 0, 4);
        assertField(shows, "content_id", "<U18", 4, 72);
        assertField(shows, "embedding", "<f4", 76, 512, 128L);

        NpyStructuredDType profiles = fixtureHeader("v2_subarray_profiles.npy").dtype();
        assertEquals(520, profiles.itemWidthBytes());
        assertEquals(List.of("profile_id", "embedding"), names(profiles));
        assertField(profiles, "profile_id", "<i8", 0, 8);
        assertField(profiles, "embedding", "<f4", 8, 512, 128L);

        NpyStructuredHeader header = fixtureHeader("v3_subarray_channels.npy");
        assertEquals(List.of(2L), header.shape());
        NpyStructuredDType channels = header.dtype();
        assertEquals(48, channels.itemWidthBytes());
        assertEquals(List.of("profile_id", "channel_numbers", "channel_scores"), names(channels));
        assertField(channels, "profile_id", "<i8", 0, 8);
        assertField(channels, "channel_numbers", "<i4", 8, 20, 5L);
        assertField(channels, "channel_scores", "<f4", 28, 20, 5L);
    }

    @Test
    void preservesPaddingMultidimensionalStringsAndByteOrder() throws IOException {
        NpyStructuredHeader header = fixtureHeader("v3_subarray_padded.npy");
        assertEquals("[('', '|V2'), ('matrix', '>i2', (2, 3)), ('', '|V2'), ('labels', '|S3', (2,)), "
                + "('', '|V2'), ('text_\u017e', '>U2', (2, 2)), ('tag', '|u1'), ('', '|V7')]", header.descr());
        NpyStructuredDType dtype = header.dtype();
        assertEquals(64, dtype.itemWidthBytes());
        assertEquals(List.of("matrix", "labels", "text_\u017e", "tag"), names(dtype));
        assertField(dtype, "matrix", ">i2", 2, 12, 2L, 3L);
        assertField(dtype, "labels", "|S3", 16, 6, 2L);
        assertField(dtype, "text_\u017e", ">U2", 24, 32, 2L, 2L);
        assertField(dtype, "tag", "|u1", 56, 1);
    }

    @Test
    void preservesZeroDimensionsAndSharedOffsetsButNumPyCanonicalizesEmptyTupleToScalar() throws IOException {
        NpyStructuredDType dtype = fixtureHeader("v1_subarray_shapes.npy").dtype();
        assertEquals(8, dtype.itemWidthBytes());
        assertField(dtype, "empty_vector", ">i4", 0, 0, 0L);
        assertField(dtype, "empty_matrix", "<f4", 0, 0, 3L, 0L);
        assertField(dtype, "zero_s", "|S0", 0, 0);
        assertField(dtype, "zero_u", "<U0", 0, 0);
        assertField(dtype, "scalar", "<i4", 0, 4);
        assertField(dtype, "singleton", "<i4", 4, 4, 1L);
        assertTrue(dtype.descriptor().contains("('scalar', '<i4')"));

        NpyStructuredDType zero = fixtureHeader("v2_subarray_zero_record.npy").dtype();
        assertEquals(0, zero.itemWidthBytes());
        assertField(zero, "empty_s", "|S2", 0, 0, 0L);
        assertField(zero, "empty_u", ">U3", 0, 0, 3L, 0L);
        assertEquals(List.of(0L), fixtureHeader("v2_subarray_profiles_empty.npy").shape());
    }

    @Test
    void validatesFieldMetadataAndUsesFullWidthForLayoutChecks() {
        NpyDType type = NpyDType.parse(">i2");
        List<Long> shape = new ArrayList<>(List.of(2L, 3L));
        NpyStructuredField field = new NpyStructuredField("x", type, 1, shape);
        shape.clear();
        assertEquals(List.of(2L, 3L), field.subarrayShape());
        assertThrows(UnsupportedOperationException.class, () -> field.subarrayShape().clear());
        assertSame(type, field.dtype());
        assertEquals(12, field.itemWidthBytes());
        assertNotEquals(new NpyStructuredField("x", type, 1), field);
        assertEquals(new NpyStructuredField("x", type, 1), new NpyStructuredField("x", type, 1, List.of()));
        assertThrows(NullPointerException.class, () -> new NpyStructuredField("x", type, 0, null));
        assertThrows(NullPointerException.class, () -> new NpyStructuredField("x", type, 0,
                java.util.Arrays.asList(0L, null)));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredField("x", type, 0, List.of(0L, -1L)));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor", List.of(field), 12));
        assertThrows(IllegalArgumentException.class, () -> new NpyStructuredDType("descriptor",
                List.of(field, new NpyStructuredField("overlap", type, 12)), 14));
    }

    @Test
    void computesZeroBeforeProductsAndRetainsCheckedLongBoundaries() throws IOException {
        NpyStructuredDType dtype = readDescriptor("[('', '|V9223372036854775807'),"
                + "('x','<i8',(9223372036854775807,2,0),),('y','|S0',(2,))]").dtype();
        assertEquals(Long.MAX_VALUE, dtype.itemWidthBytes());
        assertField(dtype, "x", "<i8", Long.MAX_VALUE, 0, Long.MAX_VALUE, 2L, 0L);
        assertField(dtype, "y", "|S0", Long.MAX_VALUE, 0, 2L);
        NpyStructuredDType maximum = readDescriptor("[('x','|i1',(9223372036854775807,))]").dtype();
        assertEquals(Long.MAX_VALUE, maximum.itemWidthBytes());
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "[('x','<i4',())]", "[('x','<i4',(2))]", "[('x','<i4',2)]",
            "[('x','<i4',[2])]", "[('x','<i4',(2.0,))]", "[('x','<i4',('2',))]",
            "[('x','<i4',(True,))]", "[('x','<i4',(None,))]", "[('x','<i4',(0,-1))]",
            "[('x','<i4',(02,))]", "[('x','<i4',(2,,))]", "[('x','<i4',(2,),(3,))]",
            "[('x','<i4',(9223372036854775808,))]", "[('x','|S0',(9223372036854775807,2))]",
            "[('x','<i4',(9223372036854775807,))]",
            "[('', '|V9223372036854775800'),('x','<i4',(2,))]",
            "[('x','|i1',(9223372036854775807,)),('', '|V1')]",
            "[('x','<i4'),('', '|V2',(2,))]", "[('x',[('inner','<i4')],(2,))]",
            "[('x','|O',(0,))]", "[('x','|b1',(1,))]", "[('x','T',(2,))]", "[('x','<c8',(2,))]",
            "[('x','<M8',(2,))]", "[('x','|V2',(2,))]", "[('\\ud83d\\ude00','<i4',(2,))]",
            "[('x','<i4',(2,)), ('\\x78','<f4')]"
    })
    void rejectsMalformedUnsupportedOrOverflowingSubarrays(String descriptor) {
        assertThrows(IOException.class, () -> readDescriptor(descriptor), descriptor);
    }

    @ParameterizedTest
    @ValueSource(chars = {'\u000b', '\u001c', '\u2003'})
    void rejectsNonPythonWhitespaceInFieldAndShapeTuples(char separator) {
        assertThrows(IOException.class, () -> readDescriptor("[('x'," + separator + "'<i4',(2,3))]"));
        assertThrows(IOException.class, () -> readDescriptor("[('x','<i4',(2," + separator + "3))]"));
    }

    @Test
    void acceptsPythonStructuralWhitespaceWithoutChangingQuotedNames() throws IOException {
        String whitespace = " \t\f\n\r\n\r";
        String name = "x\u2003y";
        String descriptor = "[(" + whitespace + "'" + name + "'," + whitespace
                + "'<i4'," + whitespace + "(2," + whitespace + "3))]";

        NpyStructuredHeader header = readDescriptor(descriptor);
        assertEquals(descriptor, header.descr());
        assertField(header.dtype(), name, "<i4", 0, 24, 2L, 3L);
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "v1_subarray_shows.npy", "v2_subarray_profiles_empty.npy", "v2_subarray_zero_record.npy",
            "v3_subarray_channels.npy", "v1_subarray_shapes.npy"
    })
    void eagerFactoriesConsumeExactlyOneArrayAndHonorOwnership(String name) throws IOException {
        byte[] bytes = fixture(name);
        for (boolean explicitOptions : List.of(false, true)) {
            for (boolean owned : List.of(false, true)) {
                ProbeInput input = new ProbeInput(bytes);
                input.boundary = bytes.length;
                NpyReadOptions options = new NpyReadOptions(true);
                NpyStructuredArray eager = owned
                        ? (explicitOptions ? NpyReader.readStructured(TrackingPath.forInput(input), options)
                                : NpyReader.readStructured(TrackingPath.forInput(input)))
                        : (explicitOptions ? NpyReader.readStructured(input, options)
                                : NpyReader.readStructured(input));
                assertEquals(bytes.length, input.position);
                assertEquals(owned ? 1 : 0, input.closeCalls);
                for (NpyStructuredField field : eager.dtype().fields()) {
                    List<Long> shape = new ArrayList<>(eager.shape());
                    shape.addAll(field.subarrayShape());
                    assertEquals(shape, eager.field(field.name()).shape());
                }
            }
        }
    }

    @Test
    void eagerlyLoadsAllThreeIssueLayoutsAndCopiesOnlyTheRequestedSnapshot() throws IOException {
        NpyStructuredArray shows = eagerFixture("v1_subarray_shows.npy");
        NpyArray embedding = shows.field("embedding");
        assertSame(embedding, shows.field("embedding"));
        assertEquals(List.of(2L, 128L), embedding.shape());
        assertEquals("<f4", embedding.dtype().descriptor());
        float[] flattened = embedding.toFloatArray();
        for (int i = 0; i < flattened.length; i++) {
            assertEquals((float) i, flattened[i]);
        }
        assertEquals(255f, embedding.getFloat(1, 127));
        flattened[255] = -1;
        assertEquals(255f, embedding.getFloat(1, 127));
        assertEquals(42, shows.field("show_id").getLong(1));
        assertEquals("show-42", shows.field("content_id").getString(1));
        NpyRecord snapshot = shows.getRecord(1);
        assertEquals(42, snapshot.getLong("show_id"));
        assertEquals(List.of(128L), snapshot.field("embedding").shape());
        assertEquals(255f, snapshot.field("embedding").getFloat(127));
        assertNotSame(embedding, snapshot.field("embedding"));
        assertSame(snapshot.field("embedding"), snapshot.field("embedding"));
        assertThrows(IllegalArgumentException.class, () -> snapshot.getFloat("embedding"));
        float[] snapshotExport = snapshot.field("embedding").toFloatArray();
        snapshotExport[127] = -1;
        assertEquals(255f, snapshot.field("embedding").getFloat(127));
        assertEquals(255f, embedding.getFloat(1, 127));
        assertEquals(255f, shows.getRecord(1).field("embedding").getFloat(127));

        NpyStructuredArray profiles = eagerFixture("v2_subarray_profiles.npy");
        assertEquals(456, profiles.field("profile_id").getLong(1));
        assertEquals(-255f, profiles.field("embedding").getFloat(1, 127));
        NpyStructuredArray channels = eagerFixture("v3_subarray_channels.npy");
        assertEquals(List.of(2L, 5L), channels.field("channel_numbers").shape());
        assertArrayEquals(new long[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9},
                channels.field("channel_numbers").toLongArray());
        assertArrayEquals(new float[]{0, .5f, 1, 1.5f, 2, 2.5f, 3, 3.5f, 4, 4.5f},
                channels.field("channel_scores").toFloatArray());
    }

    @Test
    void eagerlyDecodesAllNumericWidthsAndByteOrders() throws IOException {
        NpyStructuredArray eager = eagerFixture("v3_subarray_numeric.npy");
        for (int width : new int[]{1, 2, 4, 8}) {
            long high = 1L << (width * Byte.SIZE - 1);
            assertArrayEquals(new long[]{-high, high - 1}, eager.field("i" + width).toLongArray());
            if (width < 8) {
                assertArrayEquals(new long[]{high, 2 * high - 1}, eager.field("u" + width).toLongArray());
            }
        }
        NpyArray unsigned = eager.field("u8");
        assertArrayEquals(new long[]{Long.MIN_VALUE, -1}, unsigned.toUnsignedLongBitsArray());
        assertEquals(new BigInteger("18446744073709551615"), unsigned.getUnsignedLong(0, 1));
        for (String order : List.of("le", "be")) {
            assertArrayEquals(new float[]{-0f, 1.25f}, eager.field("f4" + order).toFloatArray());
            assertArrayEquals(new double[]{-0d, 1.25}, eager.field("f8" + order).toDoubleArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void eagerlyDecodesPaddedMultidimensionalStringsWithAggregateBudget(boolean preserve) throws IOException {
        byte[] bytes = fixture("v3_subarray_padded.npy");
        // Parent/projected strides, length table, string arrays, scalar scratch/slots,
        // maximum U workspace, reusable U chunk, and expanded storage for both records.
        long budget = 8 + (24 + 16 + 24) + 4 * 4 + 2 * 64 + (8 + 4 * 8)
                + (4 * 8 + 16 * 1024 + 256) + 8192
                + 2 * (12 + 6 + 4 * (8 + 104) + 1);
        ProbeInput tooSmall = new ProbeInput(bytes);
        IOException limit = assertThrows(IOException.class,
                () -> NpyReader.readStructured(tooSmall, new NpyReadOptions(preserve, budget - 1)));
        assertTrue(limit.getMessage().contains("of " + budget + " bytes"));
        assertEquals(tooSmall.headerEnd, tooSmall.position);
        assertEquals(0, tooSmall.closeCalls);

        ProbeInput input = new ProbeInput(bytes);
        input.boundary = bytes.length;
        NpyStructuredArray array = NpyReader.readStructured(TrackingPath.forInput(input),
                new NpyReadOptions(preserve, budget));
        assertEquals(bytes.length, input.position);
        assertEquals(1, input.closeCalls);
        NpyArray matrix = array.field("matrix");
        assertEquals(List.of(2L, 2L, 3L), matrix.shape());
        assertEquals(10, matrix.getLong(1, 1, 1));
        assertEquals(2, array.dtype().field("matrix").offsetBytes());
        assertEquals(64, array.dtype().itemWidthBytes());
        NpyArray labels = array.field("labels");
        byte[] expected = preserve ? new byte[]{'F', 0, 0} : new byte[]{'F'};
        assertArrayEquals(expected, labels.getBytes(1, 1));
        assertEquals(preserve ? "F\0\0" : "F", labels.getString(StandardCharsets.US_ASCII, 1, 1));
        labels.toBytesArray()[3][0] = 'Z';
        assertArrayEquals(expected, labels.getBytes(1, 1));
        NpyArray text = array.field("text_\u017e");
        assertArrayEquals(new String[]{"A", "\u017d", "\ud83d\ude00", "BC", "X", "Y", "Z", ""},
                text.toStringArray());
        text.toStringArray()[4] = "changed";
        assertEquals("X", text.getString(1, 0, 0));
        NpyRecord row = array.getRecord(1);
        assertEquals(2, row.getLong("tag"));
        NpyArray rowLabels = row.field("labels");
        assertArrayEquals(expected, rowLabels.getBytes(1));
        byte[][] exportedLabels = rowLabels.toBytesArray();
        exportedLabels[0][0] = 'Z';
        exportedLabels[1][0] = 'Z';
        byte[] expectedFirst = preserve ? new byte[]{'D', 'E', 0} : new byte[]{'D', 'E'};
        assertArrayEquals(expectedFirst, rowLabels.getBytes(0));
        assertArrayEquals(expected, rowLabels.getBytes(1));
        assertArrayEquals(expectedFirst, labels.getBytes(1, 0));
        assertArrayEquals(expected, labels.getBytes(1, 1));
        NpyArray nextRowLabels = array.getRecord(1).field("labels");
        assertArrayEquals(expectedFirst, nextRowLabels.getBytes(0));
        assertArrayEquals(expected, nextRowLabels.getBytes(1));
        assertEquals("Z", row.field("text_\u017e").getString(1, 0));
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void eagerBudgetCountsScalarStringStagingAndSubarrayUnicodeWorkspaceOnlyForNonemptyParents(int count)
            throws IOException {
        String descriptor = "[('tag','|S3'),('marker','<U1'),('text','<U2',(2,))]";
        byte[] payload = count == 0 ? new byte[0] : ByteBuffer.allocate(23).order(ByteOrder.LITTLE_ENDIAN)
                .put(new byte[]{'A', 'B', 0}).putInt('M')
                .putInt('X').putInt(0).putInt('Y').putInt('Z').array();
        byte[] bytes = npy(descriptor, "(" + count + ",)", false, payload);
        // Parent/projected strides, length table, and three string column reserves.
        long fixed = 8 + 2 * 8 + 3 * 4 + 3 * 64;
        // Scalar bit slots and scratch, S staging, U staging, peak U workspace, reusable U chunk.
        long workspace = (3 * 8 + 8) + (3 * 8 + 3) + 3 * 8
                + (4 * 8 + 16 * 1024 + 256) + 8192;
        long perRecord = 3 + (4 + 104) + 2 * (8 + 104);
        long budget = fixed + (count == 0 ? 0 : workspace + count * perRecord);

        ProbeInput tooSmall = new ProbeInput(bytes);
        IOException limit = assertThrows(IOException.class,
                () -> NpyReader.readStructured(tooSmall, new NpyReadOptions(false, budget - 1)));
        assertTrue(limit.getMessage().contains("of " + budget + " bytes"));
        assertEquals(tooSmall.headerEnd, tooSmall.position);
        assertEquals(tooSmall.headerEnd, tooSmall.reads);

        for (boolean finite : List.of(true, false)) {
            ProbeInput input = new ProbeInput(bytes);
            input.boundary = bytes.length;
            NpyStructuredArray array = finite
                    ? NpyReader.readStructured(input, new NpyReadOptions(false, budget))
                    : NpyReader.readStructured(input);
            assertEquals(bytes.length, input.position);
            assertEquals(bytes.length, input.reads);
            assertEquals(List.of((long) count, 2L), array.field("text").shape());
            if (count == 0) {
                assertArrayEquals(new byte[0][], array.field("tag").toBytesArray());
                assertArrayEquals(new String[0], array.field("marker").toStringArray());
                assertArrayEquals(new String[0], array.field("text").toStringArray());
            } else {
                assertArrayEquals(new byte[]{'A', 'B'}, array.field("tag").getBytes(0));
                assertEquals("M", array.field("marker").getString(0));
                assertArrayEquals(new String[]{"X", "YZ"}, array.field("text").toStringArray());
            }
        }
    }

    @Test
    void eagerEmptyAndZeroByteShapesAndFortranMetadata() throws IOException {
        NpyStructuredArray empty = eagerFixture("v2_subarray_profiles_empty.npy");
        assertEquals(List.of(0L, 128L), empty.field("embedding").shape());
        assertArrayEquals(new float[0], empty.field("embedding").toFloatArray());
        assertThrows(IndexOutOfBoundsException.class, () -> empty.getRecord(0));
        NpyStructuredArray shapes = eagerFixture("v1_subarray_shapes.npy");
        assertEquals(List.of(2L, 1L), shapes.field("singleton").shape());
        assertEquals(0, shapes.field("singleton").getLong(1, 0));
        assertEquals(List.of(2L), shapes.field("scalar").shape());
        assertEquals(List.of(2L, 3L, 0L), shapes.field("empty_matrix").shape());
        assertEquals(0, shapes.getRecord(1).field("empty_matrix").elementCount());
        assertEquals(0, eagerFixture("v2_subarray_zero_record.npy").field("empty_s").elementCount());

        byte[] payload = {1, 2, 3, 4, 5, 6};
        NpyStructuredArray fortran = NpyReader.readStructured(new ByteArrayInputStream(npy(
                "[('s','|i1'),('m','|i1',(2,1)),('huge','<U999999999',(9223372036854775807,2,0)),"
                        + "('zero_s','|S0',(2,)),('zero_u','<U0',(2,))]", "(2,)", true, payload)));
        assertTrue(fortran.fortranOrder());
        assertTrue(fortran.field("s").fortranOrder());
        assertFalse(fortran.field("m").fortranOrder());
        assertEquals(6, fortran.field("m").getLong(1, 1, 0));
        assertEquals(List.of(2L, Long.MAX_VALUE, 2L, 0L), fortran.field("huge").shape());
        assertArrayEquals(new byte[0], fortran.getRecord(1).field("zero_s").getBytes(1));
        assertArrayEquals(new String[]{"", "", "", ""}, fortran.field("zero_u").toStringArray());
    }

    @ParameterizedTest
    @ValueSource(strings = {"[('a','|i1',(1073741824,))]", "[('a','|S8',(134217728,))]",
            "[('a','<U1',(9223372036854775807,0)),('b','|S0',(9223372036854775807,))]",
            "[('a','|S16777217',(1,))]", "[('a','<U4194305',(1,))]",
            "[('a','|i1',(2,)),('','|V9223372036854775805')]"})
    void eagerRejectsInfeasibleLayoutsBeforePayload(String descriptor) {
        byte[] bytes = npy(descriptor, "(2,)", false, new byte[0]);
        for (boolean owned : List.of(false, true)) {
            ProbeInput input = new ProbeInput(bytes);
            IOException error = assertThrows(IOException.class, () -> {
                if (owned) {
                    NpyReader.readStructured(TrackingPath.forInput(input));
                } else {
                    NpyReader.readStructured(input);
                }
            });
            assertTrue(error.getMessage().matches(".*(capacity|byte limit|payload size).*"));
            assertEquals(input.headerEnd, input.position);
            assertEquals(owned ? 1 : 0, input.closeCalls);
        }
    }

    @Test
    void eagerAggregateEstimateCanOverflowEvenWhenExpandedColumnsFit() throws IOException {
        List<String> fields = new ArrayList<>();
        for (int i = 0; i < 256; i++) {
            fields.add("('u" + i + "','<U4194304',(1,))");
        }
        String descriptor = "[" + String.join(",", fields) + "]";
        int records = Integer.MAX_VALUE - 8;
        NpyStructuredDType dtype = readDescriptor(descriptor).dtype();
        assertDoesNotThrow(() -> Math.multiplyExact(dtype.itemWidthBytes(), records));
        assertEquals(records, NpyStructuredArray.checkedLength(dtype, records, 1));
        ProbeInput input = new ProbeInput(npy(descriptor, "(" + records + ",)", false, new byte[0]));
        IOException error = assertThrows(IOException.class,
                () -> NpyReader.readStructured(input, new NpyReadOptions(false, Long.MAX_VALUE - 1)));
        assertInstanceOf(ArithmeticException.class, error.getCause());
        assertEquals(input.headerEnd, input.position);
    }

    @Test
    void eagerKeepsOriginalSubarrayReadFailureAndDoesNotReadAhead() throws IOException {
        byte[] bytes = fixture("v3_subarray_padded.npy");
        for (int offset : new int[]{3, 17, 26, 63}) {
            ProbeInput input = new ProbeInput(bytes);
            input.failAt = input.headerEnd + 64 + offset;
            input.boundary = input.failAt + 1;
            IOException original = new IOException("transient failure");
            input.readFailure = original;
            input.closeFailure = original;
            assertSame(original, assertThrows(IOException.class,
                    () -> NpyReader.readStructured(TrackingPath.forInput(input))));
            assertEquals(input.headerEnd + 64 + offset, input.position);
            assertEquals(1, input.closeCalls);

            input.bytes = Arrays.copyOf(bytes, input.position);
            ProbeInput truncated = new ProbeInput(input.bytes);
            truncated.boundary = truncated.bytes.length + 1;
            EOFException eof = assertThrows(EOFException.class, () -> NpyReader.readStructured(truncated));
            assertTrue(eof.getMessage().contains("received " + offset));
            assertEquals(0, truncated.closeCalls);
        }
    }

    @Test
    void streamsAllThreeIssueLayouts() throws IOException {
        try (NpyStructuredReader reader = openFixture("v1_subarray_shows.npy")) {
            NpyRecord record = reader.readRecord();
            assertEquals(7, record.getLong("show_id"));
            assertEquals("show-7", record.getString("content_id"));
            NpyArray embedding = record.field("embedding");
            assertSame(embedding, record.field("embedding"));
            assertEquals(List.of(128L), embedding.shape());
            assertEquals(128, embedding.elementCount());
            assertEquals(127f, embedding.getFloat(127));
            assertEquals(255f, reader.readRecord().field("embedding").getFloat(127));
            assertFalse(reader.hasNext());
            assertEquals(127f, embedding.getFloat(127));
            float[] export = embedding.toFloatArray();
            export[127] = -1;
            assertEquals(127f, embedding.getFloat(127));
            assertThrows(IllegalArgumentException.class, () -> record.getFloat("embedding"));
            assertThrows(IllegalArgumentException.class, () -> record.field("Embedding"));
            assertThrows(NullPointerException.class, () -> record.field(null));
        }
        try (NpyStructuredReader reader = openFixture("v2_subarray_profiles.npy")) {
            NpyRecord record = reader.readRecord();
            assertEquals(123, record.getLong("profile_id"));
            assertEquals(-127f, record.field("embedding").getFloat(127));
            NpyArray scalar = record.field("profile_id");
            assertSame(scalar, record.field("profile_id"));
            assertEquals(NpyVersion.V2_0, scalar.version());
            assertEquals(List.of(), scalar.shape());
            assertEquals(0, scalar.rank());
            assertEquals(1, scalar.elementCount());
            assertEquals(123, scalar.getLong());
            assertThrows(IllegalArgumentException.class, () -> scalar.getLong(0));
        }
        try (NpyStructuredReader reader = openFixture("v3_subarray_channels.npy")) {
            reader.readRecord();
            NpyRecord record = reader.readRecord();
            assertEquals(456, record.getLong("profile_id"));
            assertEquals(List.of(5L), record.field("channel_numbers").shape());
            assertEquals(List.of(5L), record.field("channel_scores").shape());
            assertArrayEquals(new long[]{5, 6, 7, 8, 9}, record.field("channel_numbers").toLongArray());
            assertArrayEquals(new float[]{2.5f, 3, 3.5f, 4, 4.5f}, record.field("channel_scores").toFloatArray());
        }
    }

    @Test
    void preservesNativeWidthNumericValuesAndByteOrder() throws IOException {
        try (NpyStructuredReader reader = openFixture("v3_subarray_numeric.npy")) {
            NpyRecord record = reader.readRecord();
            String[] signed = {"|i1", "<i2", ">i4", "<i8"};
            String[] unsigned = {"|u1", ">u2", "<u4", ">u8"};
            for (int i = 0; i < signed.length; i++) {
                int width = 1 << i;
                long highBit = 1L << (width * 8 - 1);
                NpyArray s = record.field("i" + width);
                NpyArray u = record.field("u" + width);
                assertEquals(signed[i], s.dtype().descriptor());
                assertEquals(unsigned[i], u.dtype().descriptor());
                assertArrayEquals(new long[]{-highBit, highBit - 1}, s.toLongArray());
                assertThrows(IllegalArgumentException.class, () -> record.getLong("i" + width));
                if (width < 8) {
                    assertArrayEquals(new long[]{highBit, 2 * highBit - 1}, u.toLongArray());
                } else {
                    assertArrayEquals(new long[]{Long.MIN_VALUE, -1}, u.toUnsignedLongBitsArray());
                    assertEquals(new BigInteger("9223372036854775808"), u.getUnsignedLong(0));
                    assertEquals(new BigInteger("18446744073709551615"), u.getUnsignedLong(1));
                    assertThrows(IllegalArgumentException.class, () -> record.getUnsignedLongBits("u8"));
                    assertThrows(IllegalArgumentException.class, () -> u.getLong(0));
                }
            }
            for (String order : List.of("le", "be")) {
                String prefix = order.equals("le") ? "<" : ">";
                NpyArray f4 = record.field("f4" + order);
                NpyArray f8 = record.field("f8" + order);
                assertEquals(prefix + "f4", f4.dtype().descriptor());
                assertEquals(prefix + "f8", f8.dtype().descriptor());
                assertEquals(Float.floatToRawIntBits(-0f), Float.floatToRawIntBits(f4.getFloat(0)));
                assertEquals(Double.doubleToRawLongBits(-0d), Double.doubleToRawLongBits(f8.getDouble(0)));
                assertEquals(1.25f, f4.getFloat(1));
                assertEquals(1.25, f8.getDouble(1));
                assertThrows(IllegalArgumentException.class, () -> record.getDouble("f8" + order));
            }
        }
    }

    @Test
    void streamsPaddedStringsAndMultidimensionalValuesThroughAllOverloads() throws IOException {
        for (boolean owned : List.of(false, true)) {
            for (boolean explicitOptions : List.of(false, true)) {
                ProbeInput input = new ProbeInput(fixture("v3_subarray_padded.npy"));
                NpyReadOptions options = new NpyReadOptions(true, 0);
                NpyStructuredReader reader = owned
                        ? (explicitOptions ? NpyReader.openStructured(TrackingPath.forInput(input), options)
                                : NpyReader.openStructured(TrackingPath.forInput(input)))
                        : (explicitOptions ? NpyReader.openStructured(input, options) : NpyReader.openStructured(input));
                NpyArray matrix;
                try (reader) {
                    assertEquals(input.headerEnd, input.position);
                    assertTrue(reader.hasNext());
                    input.boundary += 64;
                    NpyRecord first = reader.readRecord();
                    assertEquals(input.boundary, input.position);
                    matrix = first.field("matrix");
                    assertEquals(List.of(2L, 3L), matrix.shape());
                    assertFalse(matrix.fortranOrder());
                    assertEquals(4, matrix.getLong(1, 1));
                    assertArrayEquals(new long[]{0, 1, 2, 3, 4, 5}, matrix.toLongArray());
                    NpyArray labels = first.field("labels");
                    byte[] label = explicitOptions ? new byte[]{'A', 0, 0} : new byte[]{'A'};
                    assertArrayEquals(label, labels.getBytes(0));
                    assertEquals(explicitOptions ? "A\0\0" : "A", labels.getString(StandardCharsets.US_ASCII, 0));
                    labels.toBytesArray()[0][0] = 'Z';
                    assertArrayEquals(label, labels.getBytes(0));
                    NpyArray text = first.field("text_\u017e");
                    assertEquals("\ud83d\ude00", text.getString(1, 0));
                    assertArrayEquals(new String[]{"A", "\u017d", "\ud83d\ude00", "BC"}, text.toStringArray());
                    text.toStringArray()[0] = "changed";
                    assertEquals("A", text.getString(0, 0));
                    assertEquals(1, first.getLong("tag"));
                    assertThrows(IllegalArgumentException.class, () -> first.getBytes("labels"));
                    assertThrows(IllegalArgumentException.class,
                            () -> first.getString("labels", StandardCharsets.US_ASCII));
                    assertThrows(IllegalArgumentException.class, () -> first.getString("text_\u017e"));
                    assertEquals(input.boundary, input.position);
                    input.boundary += 64;
                    assertEquals(11, reader.readRecord().field("matrix").getLong(1, 2));
                    assertEquals(input.boundary, input.position);
                    assertFalse(reader.hasNext());
                }
                reader.close();
                assertEquals(owned ? 1 : 0, input.closeCalls);
                assertEquals(5, matrix.getLong(1, 2));
            }
        }
    }

    @Test
    void streamsEmptyParentsZeroByteRecordsAndZeroWidthFields() throws IOException {
        ProbeInput empty = new ProbeInput(fixture("v2_subarray_profiles_empty.npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(empty)) {
            assertFalse(reader.hasNext());
            assertThrows(NoSuchElementException.class, reader::readRecord);
            assertEquals(empty.headerEnd, empty.position);
        }
        ProbeInput zero = new ProbeInput(fixture("v2_subarray_zero_record.npy"));
        try (NpyStructuredReader reader = NpyReader.openStructured(zero)) {
            for (int i = 0; i < 2; i++) {
                assertTrue(reader.hasNext());
                NpyRecord record = reader.readRecord();
                assertEquals(0, record.field("empty_s").toBytesArray().length);
                NpyArray u = record.field("empty_u");
                assertEquals(List.of(3L, 0L), u.shape());
                assertEquals(0, u.toStringArray().length);
                assertThrows(IndexOutOfBoundsException.class, () -> u.getString(0, 0));
            }
            assertFalse(reader.hasNext());
            assertEquals(zero.headerEnd, zero.position);
        }
        try (NpyStructuredReader reader = openFixture("v1_subarray_shapes.npy")) {
            NpyRecord record = reader.readRecord();
            assertEquals(0, record.field("empty_vector").toLongArray().length);
            assertEquals(0, record.field("empty_matrix").toFloatArray().length);
            assertArrayEquals(new byte[0], record.field("zero_s").getBytes());
            assertEquals("", record.field("zero_u").getString());
            NpyArray singleton = record.field("singleton");
            assertEquals(List.of(1L), singleton.shape());
            assertEquals(0, singleton.getLong(0));
            assertThrows(IllegalArgumentException.class, () -> record.getLong("singleton"));
            assertEquals(0, record.getLong("scalar"));
            assertTrue(reader.hasNext());
            assertEquals(0, reader.readRecord().getLong("scalar"));
            assertFalse(reader.hasNext());
        }
        // NumPy's constructor rejects positive-count S0/U0 subarrays, but the
        // descriptor parser supports them explicitly.
        ProbeInput zeroBase = new ProbeInput(npy(
                "[('s','|S0',(2,)),('u','<U0',(2,)),('empty','|S9999999999',(0,))]",
                "(1,)", true, new byte[0]));
        try (NpyStructuredReader reader = NpyReader.openStructured(zeroBase)) {
            assertTrue(reader.fortranOrder());
            NpyRecord record = reader.readRecord();
            assertFalse(record.field("s").fortranOrder());
            assertArrayEquals(new byte[0], record.field("s").getBytes(1));
            assertArrayEquals(new String[]{"", ""}, record.field("u").toStringArray());
            assertEquals(0, record.field("empty").toBytesArray().length);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"[('a','|i1',(2147483648,))]", "[('a','|S8',(268435456,))]",
            "[('a','<U1',(2147483647,))]", "[('a','|S16777217',(1,))]",
            "[('a','<U4194305',(1,))]", "[('a','|i1',(2,)),('','|V9223372036854775805')]"})
    void preflightsCapacityWidthAndPayloadSizeWithoutReads(String descriptor) {
        byte[] bytes = npy(descriptor, "(2,)", false, new byte[0]);
        for (boolean owned : List.of(false, true)) {
            ProbeInput input = new ProbeInput(bytes);
            IOException error = assertThrows(IOException.class, () -> {
                if (owned) {
                    NpyReader.openStructured(TrackingPath.forInput(input));
                } else {
                    NpyReader.openStructured(input);
                }
            });
            assertTrue(error.getMessage().matches(".*(capacity|byte limit|payload size).*"));
            assertEquals(input.headerEnd, input.position);
            assertEquals(owned ? 1 : 0, input.closeCalls);
        }
        // The layout is still inspectable/streamable as an empty parent.
        ProbeInput input = new ProbeInput(npy(descriptor, "(0,)", false, new byte[0]));
        assertDoesNotThrow(() -> {
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                assertFalse(reader.hasNext());
            }
        });
        assertEquals(input.headerEnd, input.position);
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 3, 13, 17, 26, 44, 58, 63})
    void preservesFailuresAtFieldAndPaddingBoundaries(int recordOffset) throws IOException {
        byte[] bytes = fixture("v3_subarray_padded.npy");
        IOException original = new IOException("transient read/close failure");
        for (boolean transientFailure : List.of(false, true)) {
            ProbeInput input = new ProbeInput(bytes);
            int failureAt = input.headerEnd + 64 + recordOffset;
            input.boundary = failureAt + (transientFailure ? 1 : 0);
            if (transientFailure) {
                input.failAt = failureAt;
                input.readFailure = original;
                input.closeFailure = original;
            } else {
                input.bytes = Arrays.copyOf(bytes, failureAt);
                input.boundary = failureAt + 1;
            }
            NpyStructuredReader reader = NpyReader.openStructured(TrackingPath.forInput(input));
            NpyRecord first = reader.readRecord();
            IOException error = assertThrows(IOException.class, reader::readRecord);
            if (transientFailure) {
                assertSame(original, error);
            } else {
                assertInstanceOf(EOFException.class, error);
                assertTrue(error.getMessage().contains("received " + recordOffset));
            }
            assertEquals(failureAt, input.position);
            int reads = input.reads;
            assertSame(error, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
            assertSame(error, assertThrows(IllegalStateException.class, reader::readRecord).getCause());
            reader.close();
            reader.close();
            assertSame(error, assertThrows(IllegalStateException.class, reader::readRecord).getCause());
            assertEquals(1, input.closeCalls);
            assertEquals(5, first.field("matrix").getLong(1, 2));
            assertEquals("BC", first.field("text_\u017e").getString(1, 1));
            assertEquals(reads, input.reads);
        }
    }

    @Test
    void invalidUnicodeFailsTheRecordWithoutReadingIntoTheNextField() throws IOException {
        byte[] bytes = fixture("v3_subarray_padded.npy");
        ProbeInput input = new ProbeInput(bytes);
        int malformed = input.headerEnd + 24 + 8;
        ByteBuffer.wrap(bytes).putInt(malformed, 0xd800);
        input.boundary = malformed + 8;
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            IOException error = assertThrows(IOException.class, reader::readRecord);
            assertTrue(error.getMessage().contains("Invalid Unicode scalar"));
            assertSame(error, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
            assertEquals(input.boundary, input.position);
        }
        assertEquals(0, input.closeCalls);
    }

    @Test
    void streamsDistinctUnicodeElementsAcrossReusableBufferChunks() throws IOException {
        int chunkSlots = 8192 / Integer.BYTES;
        int slots = chunkSlots + 4;
        int elementBytes = slots * Integer.BYTES;
        String first = "a".repeat(chunkSlots - 1) + "A\ud83d\ude00BC";
        String second = "z".repeat(chunkSlots - 1) + "Z\0\u017d!?";
        ByteBuffer payload = ByteBuffer.allocate(2 * elementBytes).order(ByteOrder.BIG_ENDIAN);
        first.codePoints().forEach(payload::putInt);
        payload.position(elementBytes);
        second.codePoints().forEach(payload::putInt);
        String descriptor = "[('text','>U" + slots + "',(2,))]";

        ProbeInput input = new ProbeInput(npy(descriptor, "(1,)", false, payload.array()));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            input.boundary += payload.capacity();
            NpyArray text = reader.readRecord().field("text");
            assertEquals(first, text.getString(0));
            assertEquals(second, text.getString(1));
            assertEquals(input.boundary, input.position);
            assertFalse(reader.hasNext());
        }
        NpyArray eager = NpyReader.readStructured(new ByteArrayInputStream(
                npy(descriptor, "(1,)", false, payload.array()))).field("text");
        assertEquals(first, eager.getString(0, 0));
        assertEquals(second, eager.getString(0, 1));

        // Put a surrogate in the second element's partial final chunk.
        payload.putInt(payload.capacity() - Integer.BYTES, 0xd800);
        assertThrows(IOException.class, () -> NpyReader.readStructured(new ByteArrayInputStream(
                npy(descriptor, "(1,)", false, payload.array()))));
        ProbeInput malformed = new ProbeInput(npy(descriptor, "(1,)", false, payload.array()));
        try (NpyStructuredReader reader = NpyReader.openStructured(malformed)) {
            malformed.boundary += payload.capacity();
            IOException error = assertThrows(IOException.class, reader::readRecord);
            assertTrue(error.getMessage().contains("Invalid Unicode scalar 0xd800 at slot " + (slots - 1)));
            assertSame(error, assertThrows(IllegalStateException.class, reader::hasNext).getCause());
            assertEquals(malformed.boundary, malformed.position);
        }
    }

    @Test
    void keepsCOrderAndStringSemanticsUnderFortranParentFlag() throws IOException {
        byte[] record = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
                .put(new byte[]{1, 2, 3, 4, 'A', 0, 'B', 0, (byte) 0xff, 0, 0, 0})
                .putInt('X').putInt(0).putInt('Y').array();
        byte[] payload = ByteBuffer.allocate(48).put(record).put(record).array();
        ProbeInput input = new ProbeInput(npy(
                "[('matrix','|i1',(2,2)),('s','|S4',(2,)),('u','<U3',(1,))]", "(2,)", true, payload));
        try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
            assertTrue(reader.fortranOrder());
            input.boundary += 24;
            NpyRecord first = reader.readRecord();
            NpyArray matrix = first.field("matrix");
            assertFalse(matrix.fortranOrder());
            assertEquals(2, matrix.getLong(0, 1));
            assertEquals(3, matrix.getLong(1, 0));
            NpyArray s = first.field("s");
            assertEquals("A\0B", s.getString(StandardCharsets.US_ASCII, 0));
            assertThrows(CharacterCodingException.class, () -> s.getString(StandardCharsets.UTF_8, 1));
            assertEquals("X\0Y", first.field("u").getString(0));
            assertTrue(reader.hasNext());
            input.boundary += 24;
            assertEquals(4, reader.readRecord().field("matrix").getLong(1, 1));
        }
    }

    @Test
    void eagerScalarSnapshotsAlsoProvideRankZeroByteStringProjections() throws IOException {
        byte[] bytes = npy("[('s','|S4')]", "(1,)", false, new byte[]{'A', 0, 'B', 0});
        for (boolean preserve : List.of(false, true)) {
            NpyReadOptions options = new NpyReadOptions(preserve);
            try (NpyStructuredReader reader = NpyReader.openStructured(new ByteArrayInputStream(bytes), options)) {
                NpyRecord streaming = reader.readRecord();
                NpyRecord eager = NpyReader.readStructured(new ByteArrayInputStream(bytes), options).getRecord(0);
                assertArrayEquals(streaming.getBytes("s"), streaming.field("s").getBytes());
                assertArrayEquals(eager.getBytes("s"), eager.field("s").getBytes());
                assertArrayEquals(streaming.field("s").getBytes(), eager.field("s").getBytes());
                assertEquals(NpyVersion.V3_0, eager.field("s").version());
            }
        }
    }

    private static void assertField(NpyStructuredDType dtype, String name, String descriptor,
                                    long offset, long width, Long... dimensions) {
        NpyStructuredField field = dtype.field(name);
        assertEquals(NpyDType.parse(descriptor), field.dtype());
        assertEquals(List.of(dimensions), field.subarrayShape());
        assertEquals(dimensions.length != 0, field.isSubarray());
        assertEquals(offset, field.offsetBytes());
        assertEquals(width, field.itemWidthBytes());
    }

    private static List<String> names(NpyStructuredDType dtype) {
        return dtype.fields().stream().map(NpyStructuredField::name).toList();
    }

    private static NpyStructuredHeader readDescriptor(String descriptor) throws IOException {
        return NpyFormat.readStructuredHeader(new ProbeInput(npy(descriptor, "(2, 3)", true, new byte[0])));
    }

    private static byte[] npy(String descriptor, String shape, boolean fortran, byte[] payload) {
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': " + (fortran ? "True" : "False")
                + ", 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.UTF_8);
        return ByteBuffer.allocate(12 + header.length + payload.length).order(ByteOrder.LITTLE_ENDIAN)
                .put(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0})
                .putInt(header.length).put(header).put(payload).array();
    }

    private static NpyStructuredReader openFixture(String name) throws IOException {
        return NpyReader.openStructured(new ByteArrayInputStream(fixture(name)));
    }

    private static NpyStructuredArray eagerFixture(String name) throws IOException {
        return NpyReader.readStructured(new ByteArrayInputStream(fixture(name)));
    }

    private static NpyStructuredHeader fixtureHeader(String name) throws IOException {
        byte[] bytes = fixture(name);
        ProbeInput input = new ProbeInput(bytes);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
        assertEquals(input.headerEnd, input.position);
        assertEquals(0, input.closeCalls);
        assertEquals(bytes.length - input.headerEnd, header.shape().getFirst() * header.dtype().itemWidthBytes());
        assertThrows(IOException.class, () -> NpyFormat.readHeader(new ByteArrayInputStream(bytes)));
        return header;
    }

    private static byte[] fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredSubarrayTest.class
                .getResourceAsStream("/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return input.readAllBytes();
        }
    }

    private static final class ProbeInput extends InputStream {
        private byte[] bytes;
        private final int headerEnd;
        private int boundary;
        private int position;
        private int reads;
        private int closeCalls;
        private int failAt = -1;
        private IOException readFailure;
        private IOException closeFailure;

        private ProbeInput(byte[] bytes) {
            this.bytes = bytes;
            ByteBuffer prefix = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            this.headerEnd = bytes[6] == 1 ? 10 + Short.toUnsignedInt(prefix.getShort(8))
                    : 12 + prefix.getInt(8);
            boundary = headerEnd;
        }

        @Override public int read() throws IOException {
            reads++;
            assertTrue(position < boundary, "read past allowed boundary");
            if (position == failAt) {
                failAt = -1;
                throw readFailure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
        }

        @Override public void close() throws IOException {
            closeCalls++;
            if (closeFailure != null) {
                throw closeFailure;
            }
        }
    }
}
