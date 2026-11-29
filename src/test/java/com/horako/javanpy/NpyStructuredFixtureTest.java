package com.horako.javanpy;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredFixtureTest {
    @Test
    void readsCalibrationLayoutFromEveryNpyVersion() throws IOException {
        for (int version = 1; version <= 3; version++) {
            NpyStructuredHeader header = fixture("v" + version + "_calibration.npy");
            assertEquals("[('xp', '<f8'), ('fp', '<f8')]", header.descr());
            assertEquals(List.of(2001L), header.shape());
            assertFalse(header.fortranOrder());
            assertEquals(16, header.dtype().itemWidthBytes());
            assertEquals(32016, header.shape().getFirst() * header.dtype().itemWidthBytes());
            assertFields(header, List.of("xp", "fp"), List.of("<f8", "<f8"), List.of(0L, 8L));
        }
    }

    @Test
    void readsEveryNumericWidthAndMixedEndiannessFromEveryNpyVersion() throws IOException {
        for (int version = 1; version <= 3; version++) {
            NpyStructuredHeader header = fixture("v" + version + "_mixed.npy");
            assertFields(header,
                    List.of("signed8", "unsigned8", "signed16", "unsigned16", "signed32",
                            "unsigned32", "signed64", "unsigned64", "float32", "float64"),
                    List.of("|i1", "|u1", "<i2", ">u2", ">i4", "<u4", "<i8", ">u8", "<f4", ">f8"),
                    List.of(0L, 1L, 2L, 4L, 6L, 10L, 14L, 22L, 30L, 34L));
            assertEquals(42, header.dtype().itemWidthBytes());
        }
    }

    @Test
    void preservesDeclarationOrderAndDifferentWidths() throws IOException {
        NpyStructuredHeader header = fixture("v1_reordered.npy");
        assertFields(header, List.of("fp", "xp"), List.of(">f8", "<f4"), List.of(0L, 8L));
        assertEquals(12, header.dtype().itemWidthBytes());
    }

    @Test
    void readsStandardPaddingOffsetsDictionaryAndAlignedLayouts() throws IOException {
        NpyStructuredHeader padded = fixture("v1_padded.npy");
        assertEquals("[('tag', '|u1'), ('', '|V7'), ('value', '>f8'), ('', '|V8')]", padded.descr());
        assertFields(padded, List.of("tag", "value"), List.of("|u1", ">f8"), List.of(0L, 8L));
        assertEquals(24, padded.dtype().itemWidthBytes());

        NpyStructuredHeader offsets = fixture("v1_offsets.npy");
        assertTrue(offsets.descr().startsWith("[('', '|V2'),"));
        assertFields(offsets, List.of("tag", "value"), List.of("|u1", ">f8"), List.of(2L, 16L));
        assertEquals(32, offsets.dtype().itemWidthBytes());

        NpyStructuredHeader aligned = fixture("v1_aligned.npy");
        assertFields(aligned, List.of("tag", "value", "code"),
                List.of("|u1", "<f8", "<u2"), List.of(0L, 8L, 16L));
        assertEquals(24, aligned.dtype().itemWidthBytes());
    }

    @Test
    void readsEmptyArrayAndEscapedAndUnicodeNames() throws IOException {
        NpyStructuredHeader empty = fixture("v1_empty.npy");
        assertEquals(List.of(0L), empty.shape());
        assertEquals(16, empty.dtype().itemWidthBytes());
        NpyStructuredHeader escaped = fixture("v1_escaped.npy");
        assertEquals(List.of("quote'\"\\", "line\nbreak"),
                escaped.dtype().fields().stream().map(NpyStructuredField::name).toList());
        assertEquals("<i4", escaped.dtype().field("quote'\"\\").dtype().descriptor());
        NpyStructuredHeader unicode = fixture("v3_unicode.npy");
        assertFields(unicode, List.of("teplota_\u017e", "\ud83d\ude00"),
                List.of("<f8", ">u4"), List.of(0L, 8L));
    }

    private static void assertFields(NpyStructuredHeader header, List<String> names,
                                     List<String> descriptors, List<Long> offsets) {
        List<NpyStructuredField> fields = header.dtype().fields();
        assertEquals(names, fields.stream().map(NpyStructuredField::name).toList());
        for (int i = 0; i < fields.size(); i++) {
            NpyStructuredField field = fields.get(i);
            assertSame(field, header.dtype().field(names.get(i)));
            assertEquals(descriptors.get(i), field.dtype().descriptor());
            assertEquals(offsets.get(i).longValue(), field.offsetBytes());
        }
    }

    private static NpyStructuredHeader fixture(String name) throws IOException {
        try (InputStream input = NpyStructuredFixtureTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/" + name)) {
            assertNotNull(input, name);
            return NpyFormat.readStructuredHeader(input);
        }
    }
}
