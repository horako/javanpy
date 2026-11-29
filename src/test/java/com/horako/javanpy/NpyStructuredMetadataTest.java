package com.horako.javanpy;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredMetadataTest {
    private static final NpyDType INT32 = NpyDType.parse("<i4");

    @Test
    void metadataDefensivelyCopiesCollectionsAndPreservesDescriptorAndNames() {
        NpyStructuredField first = new NpyStructuredField(" x ", INT32, 2);
        NpyStructuredField second = new NpyStructuredField("X", NpyDType.parse(">u8"), 8);
        List<NpyStructuredField> fields = new ArrayList<>(List.of(first, second));
        String expression = "[('','|V2'), (' x ', '<i4'), ('','|V2'), ('X','>u8')]";
        NpyStructuredDType dtype = new NpyStructuredDType(expression, fields, 24);
        List<Long> shape = new ArrayList<>(List.of(2L, 3L));
        NpyStructuredHeader header = new NpyStructuredHeader(dtype, true, shape);
        fields.clear();
        shape.clear();

        assertEquals(expression, dtype.descriptor());
        assertEquals(expression, header.descr());
        assertSame(dtype, header.dtype());
        assertEquals(List.of(first, second), dtype.fields());
        assertSame(first, dtype.field(" x "));
        assertSame(second, dtype.field("X"));
        assertEquals(24, dtype.itemWidthBytes());
        assertEquals(List.of(2L, 3L), header.shape());
        assertTrue(header.fortranOrder());
        assertThrows(UnsupportedOperationException.class, () -> dtype.fields().clear());
        assertThrows(UnsupportedOperationException.class, () -> header.shape().clear());
        for (String missing : List.of("x", " X ", "")) {
            assertThrows(IllegalArgumentException.class, () -> dtype.field(missing));
        }
        assertThrows(NullPointerException.class, () -> dtype.field(null));
    }

    @Test
    void validatesFieldNamesTypesAndByteRanges() {
        assertThrows(NullPointerException.class, () -> new NpyStructuredField(null, INT32, 0));
        assertThrows(NullPointerException.class, () -> new NpyStructuredField("x", null, 0));
        assertThrows(IllegalArgumentException.class, () -> new NpyStructuredField("", INT32, 0));
        assertThrows(IllegalArgumentException.class, () -> new NpyStructuredField("x", INT32, -1));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredField("x", INT32, Long.MAX_VALUE - 3));
        assertEquals(Long.MAX_VALUE - 4,
                new NpyStructuredField("x", INT32, Long.MAX_VALUE - 4).offsetBytes());
        for (String descriptor : List.of("|b1", "?")) {
            assertThrows(IllegalArgumentException.class,
                    () -> new NpyStructuredField("x", NpyDType.parse(descriptor), 0));
        }
    }

    @Test
    void acceptsStringFieldsAndZeroByteRecordsWithCheckedRanges() {
        for (String descriptor : List.of("|S0", "|U0", "<U0", ">U0", "|S2", "<U20", ">U20")) {
            NpyDType scalar = NpyDType.parse(descriptor);
            long offset = Long.MAX_VALUE - scalar.itemWidthBytes();
            NpyStructuredField field = new NpyStructuredField("string", scalar, offset);
            assertSame(scalar, field.dtype());
            assertEquals(offset, field.offsetBytes());
            if (scalar.itemWidthBytes() > 0) {
                assertThrows(IllegalArgumentException.class,
                        () -> new NpyStructuredField("string", scalar, offset + 1));
            }
        }
        List<NpyStructuredField> fields = List.of(
                new NpyStructuredField("bytes", NpyDType.parse("|S0"), 0),
                new NpyStructuredField("unicode", NpyDType.parse("|U0"), 0));
        NpyStructuredDType dtype = new NpyStructuredDType("[('bytes','|S0'),('unicode','|U0')]", fields, 0);
        assertEquals(0, dtype.itemWidthBytes());
        assertEquals(fields, dtype.fields());
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor",
                        List.of(new NpyStructuredField("x", NpyDType.parse("|S1"), 0)), 0));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor",
                        List.of(new NpyStructuredField("x", NpyDType.parse("|S0"), 1)), 0));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor", List.of(fields.getFirst(), fields.getFirst()), 0));
    }

    @Test
    void rejectsDuplicateOverlappingOutOfOrderAndOutOfBoundsFields() {
        NpyStructuredField first = new NpyStructuredField("x", INT32, 0);
        for (List<NpyStructuredField> fields : List.of(
                List.of(first, new NpyStructuredField("x", INT32, 4)),
                List.of(first, new NpyStructuredField("y", INT32, 2)),
                List.of(new NpyStructuredField("y", INT32, 4), first))) {
            assertThrows(IllegalArgumentException.class,
                    () -> new NpyStructuredDType("descriptor", fields, 8));
        }
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor", List.of(first), 3));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("[]", List.of(), 0));
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredDType("descriptor", List.of(first), -1));
        assertThrows(NullPointerException.class,
                () -> new NpyStructuredDType(null, List.of(first), 4));
        assertThrows(NullPointerException.class,
                () -> new NpyStructuredDType("descriptor", null, 4));
    }

    @Test
    void headerRetainsScalarEmptyAndHugeShapesWithoutPayloadArithmetic() {
        NpyStructuredDType dtype = new NpyStructuredDType("[('x','<i4')]",
                List.of(new NpyStructuredField("x", INT32, 0)), 4);
        for (List<Long> shape : List.of(List.<Long>of(), List.of(0L),
                List.of(Long.MAX_VALUE, 2L), List.of(Long.MAX_VALUE, 0L, Long.MAX_VALUE))) {
            assertEquals(shape, new NpyStructuredHeader(dtype, false, shape).shape());
        }
        assertThrows(IllegalArgumentException.class,
                () -> new NpyStructuredHeader(dtype, false, List.of(-1L)));
        assertThrows(NullPointerException.class, () -> new NpyStructuredHeader(null, false, List.of()));
        assertThrows(NullPointerException.class, () -> new NpyStructuredHeader(dtype, false, null));
        assertThrows(NullPointerException.class,
                () -> new NpyStructuredHeader(dtype, false, java.util.Arrays.asList((Long) null)));
    }
}
