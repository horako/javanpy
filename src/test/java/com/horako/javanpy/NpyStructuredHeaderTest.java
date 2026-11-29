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

class NpyStructuredHeaderTest {
    private static final String DESCR = "[('xp', '<f8'), ('fp', '<f8')]";
    private static final int MAX_HEADER_SIZE = 1024 * 1024;

    @ParameterizedTest
    @ValueSource(strings = {
            "\\ud800", "\\udbff", "\\udc00", "\\udfff",
            "\\U0000D800", "\\U0000DBFF", "\\U0000DC00", "\\U0000DFFF"
    })
    void rejectsPythonSurrogateCodePointsInStructuredNames(String spelling) {
        assertUnsupportedSurrogateName("[('" + spelling + "', '<i4')]");
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "\\ud83d\\ude00", "\\U0000D83D\\U0000DE00",
            "\\ud83d\\U0000DE00", "\\U0000D83D\\ude00"
    })
    void rejectsSurrogateValuedNameEvenWhenItIsTheOnlyField(String spelling) {
        assertUnsupportedSurrogateName("[('" + spelling + "', '<i4')]");
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "[('\\ud83d\\ude00', '<i4'), ('\\U0001f600', '<i4')]",
            "[('\\U0001f600', '<i4'), ('\\ud83d\\ude00', '<i4')]"
    })
    void rejectsSurrogateNamesBeforeTheyCanCollideWithSupplementaryNames(String descriptor) {
        assertUnsupportedSurrogateName(descriptor);
    }

    @ParameterizedTest
    @ValueSource(strings = {"\\U0001f600", "\\N{GRINNING FACE}", "\ud83d\ude00"})
    void acceptsOrdinarySupplementaryNameAndExactLookupInV3(String spelling) throws IOException {
        String expression = "[('" + spelling + "', '<i4'), ('\\U0001f601', '>f8')]";
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(new ByteArrayInputStream(
                fileBytes(NpyVersion.V3_0, dictionary(expression), new byte[0])));
        String grinningFace = new String(Character.toChars(0x1f600));
        String beamingFace = new String(Character.toChars(0x1f601));
        assertEquals(expression, header.descr());
        assertEquals(List.of(grinningFace, beamingFace),
                header.dtype().fields().stream().map(NpyStructuredField::name).toList());
        assertSame(header.dtype().fields().getFirst(), header.dtype().field(grinningFace));
        assertEquals(4, header.dtype().field(beamingFace).offsetBytes());
        assertThrows(IllegalArgumentException.class, () -> header.dtype().field(grinningFace + " "));
    }

    @Test
    void acceptsCodePointsBorderingSurrogatesAndSupplementaryRange() throws IOException {
        String expression = "[('\\ud7ff', '|u1'), ('\\ue000', '|u1'),"
                + " ('\\U00010000', '|u1'), ('\\U0010ffff', '|u1')]";
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(new ByteArrayInputStream(
                fileBytes(NpyVersion.V3_0, dictionary(expression), new byte[0])));
        int[] codePoints = {0xd7ff, 0xe000, 0x10000, 0x10ffff};
        for (int i = 0; i < codePoints.length; i++) {
            assertEquals(i, header.dtype().field(new String(Character.toChars(codePoints[i]))).offsetBytes());
        }
    }

    @Test
    void acceptsLiteralBackslashUTextWithoutTreatingItAsASurrogateEscape() throws IOException {
        String expression = "[('\\\\ud800', '<i4')]";
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(new ByteArrayInputStream(
                fileBytes(NpyVersion.V3_0, dictionary(expression), new byte[0])));
        assertEquals("\\ud800", header.dtype().fields().getFirst().name());
        assertSame(header.dtype().fields().getFirst(), header.dtype().field("\\ud800"));
    }

    private static void assertUnsupportedSurrogateName(String descriptor) {
        byte[] bytes = fileBytes(NpyVersion.V3_0, dictionary(descriptor), new byte[]{99});
        ProbeInput input = new ProbeInput(bytes);
        input.boundary = bytes.length - 1;
        IOException error = assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(input));
        assertTrue(error.getMessage().contains("surrogate-valued Unicode code point"), error.getMessage());
        assertTrue(error.getMessage().contains("not supported"), error.getMessage());
        assertFalse(error.getMessage().contains("Duplicate"), error.getMessage());
        assertEquals(input.boundary, input.position);
        assertEquals(input.boundary, input.calls);
        assertFalse(input.closed);
    }

    @Test
    void preservesExactExpressionAndDecodesEscapesWithoutNormalizingNames() throws IOException {
        String expression = "[ ( '\\x78', '\\x3cf8', ), (\" X \", '>u2'),"
                + " ('\\u00e9', '|i1'), ('e\\u0301', '|i1'), ('\\U0001f600', '<f4'), ]";
        NpyStructuredHeader header = read(expression);
        assertEquals(expression, header.descr());
        assertEquals(expression, header.dtype().descriptor());
        assertEquals(List.of("x", " X ", "\u00e9", "e\u0301", "\ud83d\ude00"),
                header.dtype().fields().stream().map(NpyStructuredField::name).toList());
        assertEquals("<f8", header.dtype().field("x").dtype().descriptor());
        assertEquals(8, header.dtype().field(" X ").offsetBytes());
        assertThrows(IllegalArgumentException.class, () -> header.dtype().field("X"));
    }

    @Test
    void acceptsExistingStringEscapeGrammarForNames() throws IOException {
        String name = "\\a\\b\\f\\n\\r\\t\\v\\101\\x42\\u0043"
                + "\\U00000044\\N{LATIN CAPITAL LETTER E}\\\\\\'\\\"";
        NpyStructuredHeader header = read("[('" + name + "', '<i4')]");
        assertEquals("\u0007\b\f\n\r\t\u000bABCDE\\'\"",
                header.dtype().fields().getFirst().name());
        assertEquals("ab", read("[('a\\\nb', '<i4')]").dtype().fields().getFirst().name());
        assertEquals("ab", read("[('a\\\r\nb', '<i4')]").dtype().fields().getFirst().name());
    }

    @Test
    void acceptsAllNumericWidthsAndExistingOrderMarkers() throws IOException {
        for (String marker : List.of("", "=", "<", ">")) {
            for (String kind : List.of("i", "u", "f")) {
                for (int width : kind.equals("f") ? List.of(4, 8) : List.of(1, 2, 4, 8)) {
                    String descriptor = marker + kind + width;
                    NpyStructuredField field = read("[('number', '" + descriptor + "')]")
                            .dtype().field("number");
                    assertEquals(NpyDType.parse(descriptor), field.dtype());
                    assertEquals(width, field.dtype().itemWidthBytes());
                }
            }
        }
        for (String descriptor : List.of("|i1", "|u1", "=i0004", ">f0008")) {
            assertEquals(descriptor,
                    read("[('number', '" + descriptor + "')]").dtype().field("number").dtype().descriptor());
        }
    }

    @Test
    void acceptsZeroPaddingAndLongWidthsWithoutAllocatingRecords() throws IOException {
        NpyStructuredHeader header = read("[('', '|V000'), ('x', '|u1'), ('', '|V0002')]");
        assertEquals(0, header.dtype().field("x").offsetBytes());
        assertEquals(3, header.dtype().itemWidthBytes());
        NpyStructuredHeader maximum = read("[('', '|V9223372036854775803'), ('x', '<i4')]");
        assertEquals(Long.MAX_VALUE - 4, maximum.dtype().field("x").offsetBytes());
        assertEquals(Long.MAX_VALUE, maximum.dtype().itemWidthBytes());
        assertEquals(1, maximum.dtype().fields().size());
    }

    @Test
    void preservesAllShapeRanksAndOrderWithoutComputingPayloadSize() throws IOException {
        for (NpyVersion version : NpyVersion.values()) {
            for (boolean fortran : List.of(false, true)) {
                for (String shape : List.of("()", "(0,)", "(2001,)", "(2, 3)",
                        "(9223372036854775807, 2)", "(9223372036854775807, 0, 9223372036854775807)")) {
                    String text = "{ 'shape': " + shape + ", \"fortran_order\": "
                            + (fortran ? "True" : "False") + ", 'descr': " + DESCR + ", }\n";
                    NpyStructuredHeader header = NpyFormat.readStructuredHeader(
                            new ByteArrayInputStream(fileBytes(version, text, new byte[0])));
                    assertEquals(fortran, header.fortranOrder());
                    assertEquals(DESCR, header.descr());
                    String scalarText = text.replace(DESCR, "'<f8'");
                    NpyHeader scalar = NpyFormat.readHeader(
                            new ByteArrayInputStream(fileBytes(version, scalarText, new byte[0])));
                    assertEquals(scalar.shape(), header.shape());
                }
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "'<i4'", "{'names':['x'],'formats':['<i4'],'offsets':[0],'itemsize':4}",
            "(('x', '<i4'),)", "[]", "[('', '|V4')]",
            "[('x', '<i4'), ('x', '>i4')]", "[('x','<i4'), ('\\x78','<i4')]",
            "[('x', [('y', '<i4')])]", "[('x', ('<i4', (2,)))]",
            "[('x', {'names':['y'],'formats':['<i4']})]",
            "[('x', '<i4', (2,))]", "[('x', '<i4', 8)]",
            "[(('title', 'x'), '<i4')]", "[['x', '<i4']]",
            "[('x', '<i4')", "[('x' '<i4')]", "[('x',)]", "[('x', '<i4',,)]",
            "[('x', '<i4') ('y', '<i4')]", "[('x', '<i4'),,]", "[('x', '<i4')] garbage",
            "[('x', '<i4') for x in range(10)]", "__import__('os').system('false')",
            "[('x', '<i4'), {'y': '<f8'}]",
            "[('', 'V4'), ('x', '<i4')]", "[('', '<V4'), ('x', '<i4')]",
            "[('', '|V'), ('x', '<i4')]", "[('', '|V-1'), ('x', '<i4')]",
            "[('', '|V+1'), ('x', '<i4')]", "[('', '|V1.0'), ('x', '<i4')]",
            "[('', '|V 1'), ('x', '<i4')]", "[('', '|V\\u0661'), ('x', '<i4')]",
            "[('', '<i4'), ('x', '<i4')]",
            "[('', '|V9223372036854775808'), ('x', '<i4')]",
            "[('', '|V9223372036854775807'), ('x', '|u1')]",
            "[('x', '|u1'), ('', '|V9223372036854775807')]",
            "[('x', '|u1'), ('', '|V9223372036854775806'), ('', '|V1')]"
    })
    void rejectsMalformedUnsupportedAndOverflowingDescriptors(String descriptor) {
        IOException error = assertThrows(IOException.class, () -> read(descriptor), descriptor);
        assertTrue(error.getMessage().contains("header offset"), error.getMessage());
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "|b1", "?", "|S1", "<U1", "|O", "|O8", "<c8", "<c16",
            "<M8", "<m8", "|V8", "T", "<f2", "<f16", "<i3", "<u16",
            "|i2", "|u8", "|f8", "", "<", "i-4", "i4x"
    })
    void rejectsUnsupportedOrMalformedNamedScalarTypes(String descriptor) {
        IOException error = assertThrows(IOException.class, () -> read("[('x', '" + descriptor + "')]"));
        assertTrue(error.getMessage().contains("structured field"), error.getMessage());
    }

    @ParameterizedTest
    @ValueSource(strings = {"\\q", "\\x", "\\xGG", "\\u123", "\\U00110000",
            "\\N{}", "\\N{NOT A CHARACTER}", "a\nb", "a\rb"})
    void rejectsMalformedNameEscapes(String name) {
        assertThrows(IOException.class, () -> read("[('" + name + "', '<i4')]"));
    }

    @ParameterizedTest
    @ValueSource(strings = {
            "{}", "{'descr': %s}", "{'descr': %s, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': False}",
            "{'descr': %s, 'fortran_order': False, 'shape': (1,), 'extra': 1}",
            "{'descr': %s, 'descr': %s, 'fortran_order': False, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': False, 'fortran_order': True, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': False, 'shape': (1,), 'shape': (2,)}",
            "{'descr': %s, 'fortran_order': false, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': TrueX, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': 0, 'shape': (1,)}",
            "{'descr': %s, 'fortran_order': False, 'shape': (1)}",
            "{'descr': %s, 'fortran_order': False, 'shape': [1]}",
            "{'descr': %s, 'fortran_order': False, 'shape': (-1,)}",
            "{'descr': %s, 'fortran_order': False, 'shape': (01,)}",
            "{'descr': %s, 'fortran_order': False, 'shape': (9223372036854775808,)}",
            "{'descr': %s, 'fortran_order': False, 'shape': (1,)} trailing"
    })
    void preservesStrictDictionaryAndShapeGrammar(String template) {
        String text = template.replace("%s", DESCR) + "\n";
        assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(
                new ByteArrayInputStream(fileBytes(NpyVersion.V1_0, text, new byte[0]))));
    }

    @Test
    void scalarApiStillRejectsStructuredDescriptorsAndDoesNotValidateScalarDtypes() throws IOException {
        for (String descriptor : List.of(DESCR, "[('x', '<i4')]", "[]")) {
            IOException error = assertThrows(IOException.class, () -> NpyFormat.readHeader(
                    new ByteArrayInputStream(fileBytes(NpyVersion.V1_0, dictionary(descriptor), new byte[0]))));
            assertTrue(error.getMessage().contains("Structured dtype descriptors are not supported"));
        }
        for (String scalar : List.of("|O", "|V1", "<f2", "anything", "")) {
            assertEquals(scalar, NpyFormat.readHeader(new ByteArrayInputStream(fileBytes(
                    NpyVersion.V1_0, dictionary("'" + scalar + "'"), new byte[0]))).descr());
        }
        assertThrows(NullPointerException.class, () -> NpyFormat.readStructuredHeader(null));
    }

    @Test
    void validatesVersionEncodingAndTerminalNewline() {
        byte[] valid = fileBytes(NpyVersion.V1_0, dictionary(DESCR), new byte[0]);
        byte[] badMagic = valid.clone();
        badMagic[0] = 0;
        assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(new ByteArrayInputStream(badMagic)));
        byte[] badVersion = valid.clone();
        badVersion[6] = 4;
        assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(new ByteArrayInputStream(badVersion)));
        for (NpyVersion version : NpyVersion.values()) {
            byte[] noNewline = fileBytes(version, dictionary(DESCR).stripTrailing(), new byte[0]);
            assertThrows(IOException.class,
                    () -> NpyFormat.readStructuredHeader(new ByteArrayInputStream(noNewline)));
            byte[] invalidEncoding = dictionary(DESCR).getBytes(StandardCharsets.US_ASCII);
            invalidEncoding[invalidEncoding.length - 2] = (byte) 0xff;
            assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(new ByteArrayInputStream(
                    fileBytes(version, invalidEncoding, new byte[0]))));
        }
        for (NpyVersion version : List.of(NpyVersion.V1_0, NpyVersion.V2_0)) {
            byte[] nonAscii = dictionary("[('\u00e9','<i4')]").getBytes(StandardCharsets.UTF_8);
            assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(
                    new ByteArrayInputStream(fileBytes(version, nonAscii, new byte[0]))));
        }
    }

    @Test
    void enforcesExistingHeaderLimitBeforeReadingOversizedBody() throws IOException {
        byte[] content = dictionary(DESCR).stripTrailing().getBytes(StandardCharsets.US_ASCII);
        byte[] maximum = Arrays.copyOf(content, MAX_HEADER_SIZE);
        Arrays.fill(maximum, content.length, maximum.length - 1, (byte) ' ');
        maximum[maximum.length - 1] = '\n';
        for (NpyVersion version : List.of(NpyVersion.V2_0, NpyVersion.V3_0)) {
            ProbeInput accepted = new ProbeInput(fileBytes(version, maximum, new byte[]{99}));
            accepted.boundary = accepted.bytes.length - 1;
            assertEquals(DESCR, NpyFormat.readStructuredHeader(accepted).descr());
            assertEquals(accepted.boundary, accepted.position);

            ProbeInput rejected = new ProbeInput(prefix(version, MAX_HEADER_SIZE + 1L));
            rejected.boundary = rejected.bytes.length;
            IOException error = assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(rejected));
            assertTrue(error.getMessage().contains("maximum size"));
            assertEquals(rejected.boundary, rejected.calls);
            assertFalse(rejected.closed);
        }
    }

    @Test
    void detectsTruncationAtEveryHeaderByteAndNeverClosesCallerInput() {
        for (NpyVersion version : NpyVersion.values()) {
            byte[] bytes = fileBytes(version, dictionary(DESCR), new byte[0]);
            for (int available = 0; available < bytes.length; available++) {
                ProbeInput input = new ProbeInput(Arrays.copyOf(bytes, available));
                assertThrows(EOFException.class, () -> NpyFormat.readStructuredHeader(input),
                        version + ", available " + available);
                assertFalse(input.closed);
            }
        }
    }

    @Test
    void preservesTransientIOExceptionIdentityAtEveryHeaderByteWithoutRetries() {
        for (NpyVersion version : NpyVersion.values()) {
            byte[] bytes = fileBytes(version, dictionary(DESCR), new byte[]{99});
            for (int failAt = 0; failAt < bytes.length - 1; failAt++) {
                ProbeInput input = new ProbeInput(bytes);
                input.failAt = failAt;
                assertSame(input.failure, assertThrows(IOException.class,
                        () -> NpyFormat.readStructuredHeader(input)), version + ", byte " + failAt);
                assertEquals(failAt, input.position);
                assertEquals(failAt + 1, input.calls);
                assertFalse(input.closed);
            }
        }
    }

    @Test
    void leavesPayloadOrFollowingFileUntouchedEvenWhenDeclaredPayloadIsAbsent() throws IOException {
        byte[] next = fileBytes(NpyVersion.V1_0, dictionary("'<i4'"), new byte[]{7, 0, 0, 0});
        for (NpyVersion version : NpyVersion.values()) {
            byte[] bytes = fileBytes(version, dictionary(DESCR), next);
            ProbeInput input = new ProbeInput(bytes);
            input.boundary = bytes.length - next.length;
            NpyFormat.readStructuredHeader(input);
            assertEquals(input.boundary, input.position);
            assertEquals(input.boundary, input.calls);
            assertFalse(input.closed);
            input.boundary = Integer.MAX_VALUE;
            assertEquals("<i4", NpyFormat.readHeader(input).descr());
            assertEquals(7, input.read());
        }
    }

    @Test
    void handlesShortBulkStreamWithoutInvokingItsBulkReads() throws IOException {
        byte[] bytes = fileBytes(NpyVersion.V2_0, dictionary(DESCR), new byte[]{99});
        ProbeInput input = new ProbeInput(bytes) {
            @Override
            public int read(byte[] target, int offset, int length) throws IOException {
                bulkCalls++;
                int count = 0;
                while (count < Math.min(2, length)) {
                    int value = read();
                    if (value < 0) {
                        return count == 0 ? -1 : count;
                    }
                    target[offset + count++] = (byte) value;
                }
                return count;
            }
        };
        input.boundary = bytes.length - 1;
        NpyFormat.readStructuredHeader(input);
        assertEquals(input.boundary, input.calls);
        assertEquals(0, input.bulkCalls);
        assertFalse(input.closed);
    }

    @Test
    void malformedHeaderDoesNotConsumePayloadOrCloseCallerInput() {
        for (String descriptor : List.of("[]", "[('x','|O')]", "[('x','<i4'),('x','<i4')]")) {
            byte[] bytes = fileBytes(NpyVersion.V3_0, dictionary(descriptor), new byte[]{99});
            ProbeInput input = new ProbeInput(bytes);
            input.boundary = bytes.length - 1;
            assertThrows(IOException.class, () -> NpyFormat.readStructuredHeader(input));
            assertEquals(input.boundary, input.position);
            assertEquals(input.boundary, input.calls);
            assertFalse(input.closed);
        }
    }

    private static NpyStructuredHeader read(String descriptor) throws IOException {
        return NpyFormat.readStructuredHeader(new ByteArrayInputStream(
                fileBytes(NpyVersion.V1_0, dictionary(descriptor), new byte[0])));
    }

    private static String dictionary(String descriptor) {
        return "{'descr': " + descriptor + ", 'fortran_order': False, 'shape': (2001,), }\n";
    }

    private static byte[] fileBytes(NpyVersion version, String header, byte[] payload) {
        return fileBytes(version, header.getBytes(version == NpyVersion.V3_0
                ? StandardCharsets.UTF_8 : StandardCharsets.US_ASCII), payload);
    }

    private static byte[] fileBytes(NpyVersion version, byte[] header, byte[] payload) {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.writeBytes(prefix(version, header.length));
        output.writeBytes(header);
        output.writeBytes(payload);
        return output.toByteArray();
    }

    private static byte[] prefix(NpyVersion version, long length) {
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.writeBytes(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y',
                (byte) version.major(), (byte) version.minor()});
        for (int i = 0; i < (version == NpyVersion.V1_0 ? 2 : 4); i++) {
            output.write((int) (length >>> (8 * i)) & 0xff);
        }
        return output.toByteArray();
    }

    private static class ProbeInput extends InputStream {
        final byte[] bytes;
        final IOException failure = new IOException("transient read failure");
        int position;
        int calls;
        int bulkCalls;
        int boundary = Integer.MAX_VALUE;
        int failAt = -1;
        boolean failed;
        boolean closed;

        ProbeInput(byte[] bytes) {
            this.bytes = bytes;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position >= boundary) {
                throw new AssertionError("Read beyond declared header");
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
        public void close() {
            closed = true;
            throw new AssertionError("Caller stream must not be closed");
        }
    }
}
