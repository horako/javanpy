package com.horako.javanpy;

import org.junit.jupiter.api.Test;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyEagerBudgetTest {
    @Test
    void finiteMultidimensionalBudgetsPreserveCAndFortranLogicalIndexing() throws IOException {
        for (boolean fortran : new boolean[]{false, true}) {
            byte[] payload = fortran ? new byte[]{1, 4, 2, 5, 3, 6} : new byte[]{1, 2, 3, 4, 5, 6};
            for (boolean owned : new boolean[]{false, true}) {
                for (long limit : new long[]{63, 64, 65}) {
                    ProbeInput input = input("|i1", "(2,3)", payload, fortran);
                    if (limit == 63) {
                        assertThrows(IOException.class, () -> read(input, new NpyReadOptions(false, limit), owned));
                        assertEquals(input.payloadStart, input.position);
                    } else {
                        NpyArray array = read(input, new NpyReadOptions(false, limit), owned);
                        assertEquals(fortran, array.fortranOrder());
                        for (int row = 0; row < 2; row++) {
                            for (int column = 0; column < 3; column++) {
                                assertEquals(row * 3 + column + 1, array.getLong(row, column));
                            }
                        }
                        assertEquals(input.data.length - 1, input.position);
                    }
                    assertEquals(input.position, input.calls);
                    assertEquals(owned ? 1 : 0, input.closeCalls);
                }
            }
        }
    }

    @Test
    void admittedFiniteStringLoadsPreserveFailuresIncludingSecondUnicodeChunk() throws IOException {
        List<String> descriptors = List.of("|S4", "<U2", ">U2050");
        long[] estimates = {80, 16968, 66120};
        int[] offsets = {5, 9, 8200 + 8193};
        for (int i = 0; i < descriptors.size(); i++) {
            String descriptor = descriptors.get(i);
            byte[] payload = new byte[2 * Math.toIntExact(NpyDType.parse(descriptor).itemWidthBytes())];
            NpyReadOptions options = new NpyReadOptions(true, estimates[i]);
            int offset = offsets[i];
            for (boolean owned : new boolean[]{false, true}) {
                ProbeInput input = input(descriptor, "(2,)", payload);
                input.failAt = input.payloadStart + offset;
                assertSame(input.failure, assertThrows(IOException.class, () -> read(input, options, owned)));
                assertEquals(input.payloadStart + offset, input.position);
                assertEquals(input.position + 1, input.calls);
                assertEquals(owned ? 1 : 0, input.closeCalls);
            }
            ProbeInput input = input(descriptor, "(2,)", payload);
            input.failAt = input.payloadStart + offset;
            NpyVersion version = NpyFormat.readVersion(input);
            NpyHeader header = NpyFormat.readHeader(input, version);
            NpyDType dtype = NpyDType.parse(descriptor);
            NpyValueDecoder decoder = new NpyValueDecoder(input, dtype, 2, options);
            assertSame(input.failure, assertThrows(IOException.class,
                    () -> NpyArray.read(version, header, dtype, 2, decoder, options)));
            int calls = input.calls;
            assertSame(input.failure, assertThrows(IllegalStateException.class, decoder::hasNext).getCause());
            assertSame(input.failure, assertThrows(IllegalStateException.class, () -> {
                if (dtype.kind() == NpyDType.Kind.BYTE_STRING) {
                    decoder.readBytes();
                } else {
                    decoder.readString();
                }
            }).getCause());
            assertEquals(calls, input.calls);

            ProbeInput streamingInput = input(descriptor, "(2,)", payload);
            streamingInput.failAt = streamingInput.payloadStart + offset;
            try (NpyReader reader = NpyReader.open(streamingInput, options)) {
                if (dtype.kind() == NpyDType.Kind.BYTE_STRING) {
                    reader.readBytes();
                    assertSame(streamingInput.failure, assertThrows(IOException.class, reader::readBytes));
                } else {
                    reader.readString();
                    assertSame(streamingInput.failure, assertThrows(IOException.class, reader::readString));
                }
                int streamingCalls = streamingInput.calls;
                assertSame(streamingInput.failure,
                        assertThrows(IllegalStateException.class, reader::hasNext).getCause());
                assertSame(streamingInput.failure, assertThrows(IllegalStateException.class, () -> {
                    if (dtype.kind() == NpyDType.Kind.BYTE_STRING) {
                        reader.readBytes();
                    } else {
                        reader.readString();
                    }
                }).getCause());
                assertEquals(streamingCalls, streamingInput.calls);
            }
            assertEquals(streamingInput.payloadStart + offset, streamingInput.position);
            assertEquals(streamingInput.position + 1, streamingInput.calls);
            assertEquals(0, streamingInput.closeCalls);
        }
    }

    @Test
    void scalarFactoriesEnforceInclusiveBudgetsBeforePayloadAndPreserveDecodedValues() throws IOException {
        List<String> descriptors = List.of("|i1", "<i8", "|u1", "<u8", "<f4", ">f8", "|b1",
                "|S2", "<U1", ">U1", "|S0", "<U0");
        long[] estimates = {24, 24, 24, 24, 16, 24, 10, 76, 16944, 16944, 72, 16920};
        for (int i = 0; i < descriptors.size(); i++) {
            String descriptor = descriptors.get(i);
            NpyDType dtype = NpyDType.parse(descriptor);
            byte[] payload = new byte[2 * Math.toIntExact(dtype.itemWidthBytes())];
            for (int j = 0; j < payload.length; j++) {
                payload[j] = (byte) (j + 1);
            }
            if (dtype.kind() == NpyDType.Kind.UNICODE && payload.length != 0) {
                ByteBuffer.wrap(payload).order(descriptor.startsWith(">") ? ByteOrder.BIG_ENDIAN
                        : ByteOrder.LITTLE_ENDIAN).putInt('A').putInt(0x1f600);
            }
            if (dtype.kind() == NpyDType.Kind.BYTE_STRING && payload.length != 0) {
                payload[1] = 0;
                payload[3] = 0;
            }
            long estimate = estimates[i];
            for (boolean preserve : new boolean[]{false, true}) {
                NpyArray expected = NpyReader.read(input(descriptor, "(2,)", payload),
                        new NpyReadOptions(preserve));
                for (boolean owned : new boolean[]{false, true}) {
                    for (long limit : new long[]{estimate - 1, estimate, estimate + 1}) {
                        ProbeInput input = input(descriptor, "(2,)", payload);
                        NpyReadOptions options = NpyReadOptions.builder()
                                .preserveStringPadding(preserve).maxEagerAllocationBytes(limit).build();
                        if (limit < estimate) {
                            IOException failure = assertThrows(IOException.class,
                                    () -> read(input, options, owned), descriptor);
                            assertEquals("Estimated eager allocation of " + estimate
                                    + " bytes exceeds configured limit of " + limit + " bytes", failure.getMessage());
                            assertEquals(input.payloadStart, input.position);
                        } else {
                            assertValuesEqual(expected, read(input, options, owned));
                            assertEquals(input.data.length - 1, input.position);
                        }
                        assertEquals(input.position, input.calls);
                        assertEquals(owned ? 1 : 0, input.closeCalls);
                        assertEquals(limit < estimate && payload.length != 0
                                ? Byte.toUnsignedInt(payload[0]) : 99, input.read());
                    }
                }
            }
        }
    }

    @Test
    void unlimitedPreflightAcceptsRepresentationsAboveTheFormerCapWithoutAllocating() throws IOException {
        for (NpyReadOptions options : List.of(NpyReadOptions.DEFAULT, new NpyReadOptions(true),
                NpyReadOptions.builder().build(), new NpyReadOptions(false, Long.MAX_VALUE))) {
            assertEquals(40_000_000, NpyArray.checkedLength(NpyDType.parse("|i1"), 40_000_000, 1, options));
            assertEquals(300_000_000, NpyArray.checkedLength(NpyDType.parse("|S1"), 300_000_000, 1, options));
            assertEquals(3_000_000, NpyArray.checkedLength(NpyDType.parse("<U0"), 3_000_000, 1, options));
            assertEquals(Integer.MAX_VALUE,
                    NpyArray.checkedLength(NpyDType.parse("<U1"), Integer.MAX_VALUE, 1, options));
            assertEquals(0, NpyArray.checkedLength(NpyDType.parse("|i1"), 0, Integer.MAX_VALUE, options));
        }
        assertThrows(IOException.class, () -> NpyArray.checkedLength(NpyDType.parse("|i1"),
                40_000_000, 1, new NpyReadOptions(false, 256L * 1024 * 1024)));
    }

    @Test
    void everyModeRetainsFlatByteStorageAndElementCountCapacities() throws IOException {
        for (long budget : new long[]{0, 256L * 1024 * 1024, Long.MAX_VALUE - 1, Long.MAX_VALUE}) {
            NpyReadOptions options = new NpyReadOptions(false, budget);
            for (String descriptor : List.of("|i1", "<f4", "|b1", "|S0", "<U0")) {
                assertThrows(IOException.class, () -> NpyArray.checkedLength(NpyDType.parse(descriptor),
                        (long) Integer.MAX_VALUE + 1, 1, options));
                assertThrows(IOException.class, () -> NpyArray.checkedLength(NpyDType.parse(descriptor),
                        -1, 1, options));
            }
            IOException capacity = assertThrows(IOException.class, () -> NpyArray.checkedLength(
                    NpyDType.parse("|S2"), (long) Integer.MAX_VALUE / 2 + 1, 1, options));
            assertTrue(capacity.getMessage().contains("flat Java backing-storage capacity"));
            assertThrows(IOException.class,
                    () -> NpyArray.checkedLength(NpyDType.parse("|i1"), 0, -1, options));
        }
        for (long budget : new long[]{Long.MAX_VALUE - 1, Long.MAX_VALUE}) {
            NpyReadOptions options = new NpyReadOptions(false, budget);
            assertEquals(Integer.MAX_VALUE, NpyArray.checkedLength(
                    NpyDType.parse("|S1"), Integer.MAX_VALUE, 1, options));
            assertEquals(Integer.MAX_VALUE / 2, NpyArray.checkedLength(
                    NpyDType.parse("|S2"), Integer.MAX_VALUE / 2, 1, options));
            assertEquals(Integer.MAX_VALUE, NpyArray.checkedLength(
                    NpyDType.parse("|S0"), Integer.MAX_VALUE, 1, options));
        }
    }

    @Test
    void unlimitedFactoriesRetainCountShapePayloadAndStringValidationBeforeAllocation() throws IOException {
        for (long budget : new long[]{Long.MAX_VALUE - 1, Long.MAX_VALUE}) {
            NpyReadOptions options = new NpyReadOptions(false, budget);
            String[][] cases = {
                    {"|i1", "(2147483648,)"}, {"|i1", "(9223372036854775807, 2)"},
                    {"<i8", "(9223372036854775807,)"}, {"|S2", "(1073741824,)"},
                    {"|S16777217", "(1,)"}, {"<U4194305", "(1,)"},
                    {"|O", "(1,)"}, {"<f2", "(1,)"}
            };
            for (String[] test : cases) {
                ProbeInput input = input(test[0], test[1], new byte[]{42});
                assertThrows(IOException.class, () -> NpyReader.read(input, options));
                assertEquals(input.payloadStart, input.position);
                assertEquals(input.position, input.calls);
                assertEquals(0, input.closeCalls);
            }
            assertThrows(IOException.class, () -> NpyArray.checkedLength(
                    NpyDType.parse("|S9223372036854775807"), 2, 1, options));
            assertThrows(IOException.class, () -> NpyArray.checkedLength(
                    NpyDType.parse("<U4194305"), 1, 1, options));
        }
    }

    @Test
    void emptyArraysSkipElementWorkspaceButStillCountFixedStorage() throws IOException {
        for (String descriptor : List.of("|i1", "|S9223372036854775807", "<U2305843009213693951")) {
            long estimate = descriptor.equals("|i1") ? 16 : 80;
            for (long limit : new long[]{0, estimate - 1, estimate, Long.MAX_VALUE}) {
                ProbeInput input = input(descriptor, "(9223372036854775807, 0)", new byte[0]);
                NpyReadOptions options = new NpyReadOptions(false, limit);
                if (limit < estimate) {
                    assertThrows(IOException.class, () -> NpyReader.read(input, options));
                } else {
                    assertEquals(0, NpyReader.read(input, options).elementCount());
                }
                assertEquals(input.payloadStart, input.position);
                assertEquals(input.position, input.calls);
                assertEquals(99, input.read());
            }
        }
    }

    @Test
    void budgetsAreReusablePerReadAndZeroNeverMeansUnlimited() throws IOException {
        NpyReadOptions options = NpyReadOptions.builder().maxEagerAllocationBytes(8).build();
        for (int i = 0; i < 2; i++) {
            assertEquals(42, NpyReader.read(input("|i1", "()", new byte[]{42}), options).getLong());
        }
        for (String descriptor : List.of("|i1", "|b1", "|S0", "<U0")) {
            ProbeInput input = input(descriptor, "()", new byte[]{42});
            assertThrows(IOException.class, () -> NpyReader.read(input, new NpyReadOptions(false, 0)));
            assertEquals(input.payloadStart, input.position);
        }
    }

    @Test
    void scalarStreamingIgnoresEagerBudgetsIncludingZeroForBothFactories() throws IOException {
        for (long limit : new long[]{0, 1, Long.MAX_VALUE}) {
            for (boolean owned : new boolean[]{false, true}) {
                for (boolean preserve : new boolean[]{false, true}) {
                    for (String descriptor : List.of("|i1", "|b1", "|S2", "<U1")) {
                        byte[] payload = switch (descriptor) {
                            case "|S2" -> new byte[]{'A', 0};
                            case "<U1" -> new byte[]{'A', 0, 0, 0};
                            default -> new byte[]{42};
                        };
                        ProbeInput input = input(descriptor, "(1,)", payload);
                        NpyReadOptions options = new NpyReadOptions(preserve, limit);
                        try (NpyReader reader = owned ? NpyReader.open(TrackingPath.forInput(input), options)
                                : NpyReader.open(input, options)) {
                            assertEquals(input.payloadStart, input.position);
                            switch (descriptor) {
                                case "|i1" -> assertEquals(42, reader.readLong());
                                case "|b1" -> assertTrue(reader.readBoolean());
                                case "|S2" -> assertArrayEquals(preserve ? new byte[]{'A', 0}
                                        : new byte[]{'A'}, reader.readBytes());
                                case "<U1" -> assertEquals("A", reader.readString());
                                default -> fail("Unexpected dtype");
                            }
                            assertFalse(reader.hasNext());
                        }
                        assertEquals(input.data.length - 1, input.position);
                        assertEquals(owned ? 1 : 0, input.closeCalls);
                        assertEquals(99, input.read());
                    }
                }
            }
        }
    }

    @Test
    void finiteBudgetDoesNotChangeOriginalTransientIoFailureOrPathCleanup() throws IOException {
        for (boolean owned : new boolean[]{false, true}) {
            ProbeInput input = input("<i2", "(2,)", new byte[4]);
            input.failAt = input.payloadStart + 1;
            assertSame(input.failure, assertThrows(IOException.class,
                    () -> read(input, new NpyReadOptions(false, 24), owned)));
            assertEquals(input.payloadStart + 1, input.position);
            assertEquals(input.position + 1, input.calls);
            assertEquals(owned ? 1 : 0, input.closeCalls);
        }
        ProbeInput input = input("|i1", "()", new byte[]{42});
        input.closeFailure = new IOException("close failed");
        IOException budgetFailure = assertThrows(IOException.class,
                () -> read(input, new NpyReadOptions(false, 0), true));
        assertTrue(budgetFailure.getMessage().contains("configured limit"));
        assertArrayEquals(new Throwable[]{input.closeFailure}, budgetFailure.getSuppressed());
        assertEquals(input.payloadStart, input.position);
        assertEquals(1, input.closeCalls);
    }

    private static NpyArray read(ProbeInput input, NpyReadOptions options, boolean owned) throws IOException {
        return owned ? NpyReader.read(TrackingPath.forInput(input), options) : NpyReader.read(input, options);
    }

    private static void assertValuesEqual(NpyArray expected, NpyArray actual) {
        assertEquals(expected.header(), actual.header());
        switch (expected.dtype().kind()) {
            case SIGNED_INTEGER -> assertArrayEquals(expected.toLongArray(), actual.toLongArray());
            case UNSIGNED_INTEGER -> {
                if (expected.dtype().itemWidthBytes() == 8) {
                    assertArrayEquals(expected.toUnsignedLongBitsArray(), actual.toUnsignedLongBitsArray());
                } else {
                    assertArrayEquals(expected.toLongArray(), actual.toLongArray());
                }
            }
            case FLOAT -> {
                if (expected.dtype().itemWidthBytes() == 4) {
                    assertArrayEquals(expected.toFloatArray(), actual.toFloatArray());
                } else {
                    assertArrayEquals(expected.toDoubleArray(), actual.toDoubleArray());
                }
            }
            case BOOLEAN -> assertArrayEquals(expected.toBooleanArray(), actual.toBooleanArray());
            case BYTE_STRING -> assertArrayEquals(expected.toBytesArray(), actual.toBytesArray());
            case UNICODE -> assertArrayEquals(expected.toStringArray(), actual.toStringArray());
        }
    }

    private static ProbeInput input(String descriptor, String shape, byte[] payload) throws IOException {
        return input(descriptor, shape, payload, false);
    }

    private static ProbeInput input(String descriptor, String shape, byte[] payload, boolean fortran)
            throws IOException {
        byte[] header = ("{'descr': '" + descriptor + "', 'fortran_order': " + (fortran ? "True" : "False")
                + ", 'shape': " + shape + ", }\n")
                .getBytes(StandardCharsets.US_ASCII);
        ByteArrayOutputStream output = new ByteArrayOutputStream();
        output.write(new byte[]{(byte) 0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                (byte) header.length, (byte) (header.length >>> 8)});
        output.write(header);
        int payloadStart = output.size();
        output.write(payload);
        output.write(99);
        return new ProbeInput(output.toByteArray(), payloadStart);
    }

    private static final class ProbeInput extends InputStream {
        private final byte[] data;
        private final int payloadStart;
        private final IOException failure = new IOException("transient read failure");
        private int failAt = -1;
        private int position;
        private int calls;
        private int closeCalls;
        private IOException closeFailure;

        private ProbeInput(byte[] data, int payloadStart) {
            this.data = data;
            this.payloadStart = payloadStart;
        }

        @Override
        public int read() throws IOException {
            calls++;
            if (position == failAt) {
                failAt = -1;
                throw failure;
            }
            return position == data.length ? -1 : Byte.toUnsignedInt(data[position++]);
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
