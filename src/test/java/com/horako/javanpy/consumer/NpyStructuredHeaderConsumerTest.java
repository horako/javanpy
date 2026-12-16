package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyDType;
import com.horako.javanpy.NpyArray;
import com.horako.javanpy.NpyFormat;
import com.horako.javanpy.NpyReader;
import com.horako.javanpy.NpyRecord;
import com.horako.javanpy.NpyStructuredDType;
import com.horako.javanpy.NpyStructuredField;
import com.horako.javanpy.NpyStructuredHeader;
import com.horako.javanpy.NpyStructuredReader;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredHeaderConsumerTest {
    @Test
    void streamingSubarrayValuesAreUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_subarray_shows.npy")) {
            assertNotNull(input);
            try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
                NpyRecord record = reader.readRecord();
                NpyArray embedding = record.field("embedding");
                assertSame(embedding, record.field("embedding"));
                assertEquals(List.of(128L), embedding.shape());
                assertEquals(127f, embedding.getFloat(127));
                assertEquals(7, record.field("show_id").getLong());
            }
        }
    }

    @Test
    void subarrayMetadataIsUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_subarray_shows.npy")) {
            assertNotNull(input);
            NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
            NpyStructuredField embedding = header.dtype().field("embedding");
            assertEquals(List.of(2L), header.shape());
            assertEquals(List.of(128L), embedding.subarrayShape());
            assertTrue(embedding.isSubarray());
            assertEquals(4, embedding.dtype().itemWidthBytes());
            assertEquals(512, embedding.itemWidthBytes());
            assertEquals(76, embedding.offsetBytes());
            assertEquals(embedding, new NpyStructuredField("embedding", NpyDType.parse("<f4"), 76, List.of(128L)));
            NpyStructuredField show = header.dtype().field("show_id");
            assertFalse(show.isSubarray());
            assertEquals(new NpyStructuredField("show_id", NpyDType.parse("<i4"), 0), show);
        }
    }

    @Test
    void stringMetadataIsUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v3_string_mixed.npy")) {
            assertNotNull(input);
            NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
            NpyStructuredField city = header.dtype().field("city");
            assertEquals(NpyDType.Kind.UNICODE, city.dtype().kind());
            assertEquals(80, city.dtype().itemWidthBytes());
            assertEquals(0, city.offsetBytes());
            assertEquals(NpyDType.Kind.BYTE_STRING, header.dtype().field("country").dtype().kind());
            assertEquals(0, new NpyStructuredField("zero", NpyDType.parse("|S0"), 98).dtype().itemWidthBytes());
        }
    }

    @Test
    void structuredMetadataIsUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_calibration.npy")) {
            assertNotNull(input);
            NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
            NpyStructuredDType dtype = header.dtype();
            NpyStructuredField field = dtype.field("fp");
            assertEquals(List.of(2001L), header.shape());
            assertFalse(header.fortranOrder());
            assertEquals(header.descr(), dtype.descriptor());
            assertEquals(16, dtype.itemWidthBytes());
            assertEquals(List.of("xp", "fp"), dtype.fields().stream().map(NpyStructuredField::name).toList());
            assertEquals("fp", field.name());
            assertEquals(8, field.offsetBytes());
            assertEquals(NpyDType.Kind.FLOAT, field.dtype().kind());
            assertEquals(field, new NpyStructuredField("fp", NpyDType.parse("<f8"), 8));
        }
    }
}
