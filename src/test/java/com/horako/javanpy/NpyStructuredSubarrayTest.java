package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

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
    void valueFactoriesRejectBeforePayloadAndHonorOwnership(String name) throws IOException {
        byte[] bytes = fixture(name);
        for (boolean eager : List.of(false, true)) {
            for (boolean owned : List.of(false, true)) {
                HeaderOnlyInput input = new HeaderOnlyInput(bytes);
                IOException error = assertThrows(IOException.class, () -> {
                    if (owned) {
                        if (eager) {
                            NpyReader.readStructured(TrackingPath.forInput(input));
                        } else {
                            NpyReader.openStructured(TrackingPath.forInput(input));
                        }
                    } else if (eager) {
                        NpyReader.readStructured(input);
                    } else {
                        NpyReader.openStructured(input);
                    }
                });
                assertTrue(error.getMessage().contains("Structured subarray value reading is not supported"));
                assertEquals(input.headerEnd, input.position);
                assertEquals(owned ? 1 : 0, input.closeCalls);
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
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': True, 'shape': (2, 3), }\n")
                .getBytes(StandardCharsets.UTF_8);
        byte[] npy = ByteBuffer.allocate(12 + header.length).order(ByteOrder.LITTLE_ENDIAN)
                .put(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0})
                .putInt(header.length).put(header).array();
        return NpyFormat.readStructuredHeader(new HeaderOnlyInput(npy));
    }

    private static NpyStructuredHeader fixtureHeader(String name) throws IOException {
        byte[] bytes = fixture(name);
        HeaderOnlyInput input = new HeaderOnlyInput(bytes);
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

    private static final class HeaderOnlyInput extends InputStream {
        private final byte[] bytes;
        private final int headerEnd;
        private int position;
        private int closeCalls;

        private HeaderOnlyInput(byte[] bytes) {
            this.bytes = bytes;
            ByteBuffer prefix = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
            this.headerEnd = bytes[6] == 1 ? 10 + Short.toUnsignedInt(prefix.getShort(8))
                    : 12 + prefix.getInt(8);
        }

        @Override public int read() {
            assertTrue(position < headerEnd, "read past structured header");
            return Byte.toUnsignedInt(bytes[position++]);
        }

        @Override public void close() {
            closeCalls++;
        }
    }
}
