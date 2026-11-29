package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredStringMetadataTest {
    private static final String MIXED = "[('city','<U20'),('population','<i4'),('country','|S2')]";
    private static final String ZERO = "[('bytes','|S0'),('unicode','|U0')]";

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void numpyMixedFixturesPreserveWidthsOffsetsOrdersAndHeaderBoundary(int version) throws IOException {
        byte[] bytes = fixture("v" + version + "_string_mixed.npy");
        ProbeInput input = new ProbeInput(bytes, bytes.length - 2 * 98);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
        assertEquals(List.of(2L), header.shape());
        assertFalse(header.fortranOrder());
        assertEquals(98, header.dtype().itemWidthBytes());
        assertEquals(List.of("city", "population", "country", "unicode_be", "bytes_zero", "unicode_zero"),
                header.dtype().fields().stream().map(NpyStructuredField::name).toList());
        String[] descriptors = {"<U20", "<i4", "|S2", ">U3", "|S0", "<U0"};
        long[] offsets = {0, 80, 84, 86, 98, 98};
        for (int i = 0; i < descriptors.length; i++) {
            NpyStructuredField field = header.dtype().fields().get(i);
            assertEquals(NpyDType.parse(descriptors[i]), field.dtype());
            assertEquals(offsets[i], field.offsetBytes());
            assertSame(field, header.dtype().field(field.name()));
        }
        assertHeaderBoundary(input);
        assertEquals(NpyVersion.values()[version - 1],
                NpyFormat.readVersion(new ByteArrayInputStream(bytes)));
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void numpyZeroByteAndEmptyArraysHaveNoPayloadReads(int version) throws IOException {
        for (String kind : List.of("zero", "empty")) {
            byte[] bytes = fixture("v" + version + "_string_" + kind + ".npy");
            ProbeInput input = new ProbeInput(bytes, bytes.length);
            NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
            if (kind.equals("zero")) {
                assertEquals(List.of(3L), header.shape());
                assertEquals(0, header.dtype().itemWidthBytes());
                assertEquals(List.of("bytes", "unicode"),
                        header.dtype().fields().stream().map(NpyStructuredField::name).toList());
                for (NpyStructuredField field : header.dtype().fields()) {
                    assertEquals(0, field.offsetBytes());
                    assertEquals(0, field.dtype().itemWidthBytes());
                }
            } else {
                assertEquals(List.of(0L), header.shape());
                assertEquals(98, header.dtype().itemWidthBytes());
            }
            assertHeaderBoundary(input);
        }
    }

    @Test
    void numpyPaddingFixturePreservesZeroFieldsAndSerializedOffsets() throws IOException {
        byte[] bytes = fixture("v1_string_padded.npy");
        ProbeInput input = new ProbeInput(bytes, bytes.length - 56);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
        assertEquals(28, header.dtype().itemWidthBytes());
        assertEquals(List.of("bytes_zero", "city", "country", "unicode_zero", "population"),
                header.dtype().fields().stream().map(NpyStructuredField::name).toList());
        assertEquals(List.of(3L, 3L, 14L, 16L, 20L),
                header.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
        assertTrue(header.descr().startsWith("[('', '|V3'),"));
        assertTrue(header.descr().endsWith("('', '|V4')]"));
        assertHeaderBoundary(input);
        assertEquals(0xa5, Byte.toUnsignedInt(bytes[input.position]));
    }

    @Test
    void scalarStringDescriptorsAreReusedWithoutAdditionalRestrictions() throws IOException {
        for (String marker : List.of("", "<", ">", "=", "|")) {
            for (String suffix : List.of("S0", "S0002", "U0", "U0002")) {
                String scalar = marker + suffix;
                if (scalar.equals("|U0002")) {
                    continue;
                }
                NpyStructuredHeader header = read("[('x','" + scalar + "')]", "(1,)");
                assertEquals(NpyDType.parse(scalar), header.dtype().field("x").dtype());
                assertEquals(scalar, header.dtype().field("x").dtype().descriptor());
                assertEquals(NpyDType.parse(scalar).itemWidthBytes(), header.dtype().itemWidthBytes());
            }
        }
        NpyStructuredHeader maximum = read("[('x','|S9223372036854775807'),"
                + "('y','|S0'),('z','|U0')]", "(0,)");
        assertEquals(Long.MAX_VALUE, maximum.dtype().itemWidthBytes());
        assertEquals(Long.MAX_VALUE, maximum.dtype().field("z").offsetBytes());
        assertEquals(Long.MAX_VALUE - 3,
                read("[('x','<U2305843009213693951')]", "(0,)").dtype().itemWidthBytes());
    }

    @Test
    void stringMetadataPreservesExactNamesExpressionsAndArbitraryShapes() throws IOException {
        String descriptor = "[ (' X ', '|S0'), ('\\u00e9','<U1'),"
                + " ('e\\u0301','>U0'), ('\\U0001f600','|S2'), ]";
        for (String shape : List.of("()", "(0,)", "(2,3)", "(9223372036854775807,2)")) {
            NpyStructuredHeader header = read(descriptor, shape);
            assertEquals(descriptor, header.descr());
            assertEquals(descriptor, header.dtype().descriptor());
            assertEquals(List.of(" X ", "\u00e9", "e\u0301", "\ud83d\ude00"),
                    header.dtype().fields().stream().map(NpyStructuredField::name).toList());
            assertEquals(List.of(0L, 0L, 4L, 4L),
                    header.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
            assertThrows(IllegalArgumentException.class, () -> header.dtype().field("X"));
            assertNotSame(header.dtype().field("\u00e9"), header.dtype().field("e\u0301"));
        }
    }

    @Test
    void consecutiveZeroWidthFieldsShareOffsetWithFollowingNumericField() throws IOException {
        NpyStructuredHeader header = read("[('a','S0'),('b','U0'),('c','<i4')]", "(3,)");
        assertEquals(4, header.dtype().itemWidthBytes());
        assertEquals(List.of(0L, 0L, 0L),
                header.dtype().fields().stream().map(NpyStructuredField::offsetBytes).toList());
        assertEquals(NpyDType.ByteOrder.NATIVE, header.dtype().field("b").dtype().byteOrder());
    }

    @Test
    void ownedReaderRejectionSuppressesDistinctCloseFailure() {
        ProbeInput input = probe("[('wide','|S9223372036854775807')]", "(1,)");
        input.closeFailure = new IOException("close failed");
        IOException primary = assertThrows(IOException.class,
                () -> NpyReader.openStructured(TrackingPath.forInput(input)));
        assertNotSame(input.closeFailure, primary);
        assertArrayEquals(new Throwable[]{input.closeFailure}, primary.getSuppressed());
        assertEquals(input.boundary, input.position);
        assertEquals(input.boundary, input.calls);
        assertEquals(1, input.closeCalls);
    }

    @ParameterizedTest
    @ValueSource(strings = {"\\ud800", "\\udfff", "\\ud83d\\ude00", "\\U0000D83D\\U0000DE00"})
    void stringNamesStillRejectSurrogateValuedCodePoints(String name) {
        IOException error = assertThrows(IOException.class,
                () -> read("[('" + name + "','|S0'),('\\U0001f600','<U0')]", "(0,)"));
        assertTrue(error.getMessage().contains("surrogate-valued Unicode code point"));
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "[('x','|U1')]", "[('x','S')]", "[('x','U')]", "[('x','S-1')]", "[('x','U+1')]",
            "[('x','S1x')]", "[('x','U1.0')]", "[('x','S\\u0661')]",
            "[('x','S9223372036854775808')]", "[('x','U2305843009213693952')]",
            "[('x','S9223372036854775807'),('y','S1')]",
            "[('x','<U2305843009213693951'),('', '|V4')]",
            "[('x','|S0'),('x','<U0')]", "[('x','|S0'),('\\x78','|S0')]",
            "[('', '|S0')]", "[('', '<U0')]", "[]", "[('', '|V0')]",
            "[('x','|S0'),('y','|b1')]", "[('x','<U0'),('y','|O8')]",
            "[('x','S2',(2,))]", "[('x',[('y','S2')])]",
            "[('x',('U2',(2,)))]", "[(('title','x'),'S2')]",
            "[('x','S2'),('y','T')]", "[('x','S2'),('y','|V0')]"
    })
    void malformedAndUnsupportedStringLayoutsFailAtHeaderBoundary(String descriptor) {
        byte[] bytes = npy(descriptor, "(0,)");
        ProbeInput input = new ProbeInput(bytes, bytes.length - 1);
        IOException error = assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(input));
        assertTrue(error.getMessage().contains("header offset"), error.getMessage());
        assertHeaderBoundary(input);
    }

    @Test
    void scalarHeaderAndScalarDtypeParsingRemainUnchanged() throws IOException {
        for (String descriptor : List.of(MIXED, ZERO, "[('x','>U2')]")) {
            ProbeInput input = probe(descriptor, "(1,)");
            IOException error = assertThrows(IOException.class, () -> NpyFormat.readHeader(input));
            assertTrue(error.getMessage().contains("Structured dtype descriptors are not supported"));
            assertHeaderBoundary(input);
            assertThrows(IllegalArgumentException.class, () -> NpyDType.parse(descriptor));
            assertThrows(IOException.class, () -> NpyReader.open(probe(descriptor, "(1,)")));
            assertThrows(IOException.class, () -> NpyReader.read(probe(descriptor, "(1,)")));
        }
        for (String scalar : List.of("|S0", ">U2", "|U1", "U2305843009213693952", "|O8", "anything")) {
            ProbeInput input = probe("'" + scalar + "'", "()");
            assertEquals(scalar, NpyFormat.readHeader(input).descr());
            assertHeaderBoundary(input);
        }
        assertEquals(8, NpyDType.parse(">U2").itemWidthBytes());
        assertThrows(IllegalArgumentException.class, () -> NpyDType.parse("|U1"));
    }

    @Test
    void headerTruncationAndTransientFailuresPreserveIdentityAndOwnership() throws IOException {
        byte[] bytes = npy(MIXED, "(2,)");
        int headerLength = bytes.length - 1;
        for (int offset = 0; offset < headerLength; offset++) {
            ProbeInput truncated = new ProbeInput(Arrays.copyOf(bytes, offset), Integer.MAX_VALUE);
            assertThrows(EOFException.class, () -> NpyFormat.readStructuredHeader(truncated));
            assertEquals(0, truncated.closeCalls);
            ProbeInput failing = new ProbeInput(bytes, headerLength);
            failing.failAt = offset;
            assertSame(failing.failure, assertThrows(IOException.class,
                    () -> NpyFormat.readStructuredHeader(failing)));
            assertEquals(offset, failing.position);
            assertEquals(offset + 1, failing.calls);
            assertEquals(0, failing.closeCalls);
            failing.failAt = -1;
            assertEquals(Byte.toUnsignedInt(bytes[offset]), failing.read());
        }
    }

    private static NpyStructuredHeader read(String descriptor, String shape) throws IOException {
        ProbeInput input = probe(descriptor, shape);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
        assertHeaderBoundary(input);
        return header;
    }

    private static ProbeInput probe(String descriptor, String shape) {
        byte[] bytes = npy(descriptor, shape);
        return new ProbeInput(bytes, bytes.length - 1);
    }

    private static void assertHeaderBoundary(ProbeInput input) {
        assertEquals(input.boundary, input.position);
        assertEquals(input.boundary, input.calls);
        assertEquals(0, input.closeCalls);
    }

    private static byte[] fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredStringMetadataTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return input.readAllBytes();
        }
    }

    private static byte[] npy(String descriptor, String shape) {
        byte[] header = ("{'descr': " + descriptor + ", 'fortran_order': False, 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.UTF_8);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.writeBytes(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 3, 0});
        for (int i = 0; i < 4; i++) {
            output.write(header.length >>> (i * 8));
        }
        output.writeBytes(header);
        output.write(99);
        return output.toByteArray();
    }

    private static final class ProbeInput extends InputStream {
        final byte[] bytes;
        final int boundary;
        final IOException failure = new IOException("transient read failure");
        int position;
        int calls;
        int closeCalls;
        int failAt = -1;
        IOException closeFailure;

        ProbeInput(byte[] bytes, int boundary) {
            this.bytes = bytes;
            this.boundary = boundary;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position >= boundary) {
                throw new AssertionError("Read past header boundary");
            }
            if (position == failAt) {
                throw failure;
            }
            return position == bytes.length ? -1 : Byte.toUnsignedInt(bytes[position++]);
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
