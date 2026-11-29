package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyDType;
import com.horako.javanpy.NpyFormat;
import com.horako.javanpy.NpyStructuredDType;
import com.horako.javanpy.NpyStructuredField;
import com.horako.javanpy.NpyStructuredHeader;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredHeaderConsumerTest {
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
