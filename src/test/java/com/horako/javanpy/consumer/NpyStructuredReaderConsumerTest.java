package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyReadOptions;
import com.horako.javanpy.NpyReader;
import com.horako.javanpy.NpyRecord;
import com.horako.javanpy.NpyStructuredDType;
import com.horako.javanpy.NpyStructuredHeader;
import com.horako.javanpy.NpyStructuredReader;
import com.horako.javanpy.NpyVersion;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredReaderConsumerTest {
    @Test
    void structuredStreamingIsUsableOutsideLibraryPackage(@TempDir Path temp) throws IOException {
        Path path = temp.resolve("structured.npy");
        try (InputStream input = fixture()) {
            Files.copy(input, path);
        }
        NpyRecord snapshot;
        try (NpyStructuredReader reader = NpyReader.openStructured(path)) {
            NpyStructuredHeader header = reader.header();
            NpyStructuredDType dtype = reader.dtype();
            assertSame(dtype, header.dtype());
            assertEquals(NpyVersion.V1_0, reader.version());
            assertEquals(List.of(8L), reader.shape());
            assertEquals(1, reader.rank());
            assertEquals(8, reader.elementCount());
            assertFalse(reader.fortranOrder());
            assertTrue(reader.hasNext());
            snapshot = reader.readRecord();
            assertSame(dtype, snapshot.dtype());
        }
        assertEquals(-128, snapshot.getLong("signed8"));
        assertEquals(BigInteger.ZERO, snapshot.getUnsignedLong("unsigned64"));
        assertEquals(0, snapshot.getUnsignedLongBits("unsigned64"));
        assertEquals(0f, snapshot.getFloat("float32"));
        assertEquals(0d, snapshot.getDouble("float64"));
        try (InputStream input = fixture();
             NpyStructuredReader reader = NpyReader.openStructured(input, NpyReadOptions.DEFAULT)) {
            assertEquals(0, reader.readRecord().getLong("unsigned8"));
        }
    }

    private static InputStream fixture() {
        InputStream input = NpyStructuredReaderConsumerTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_stream_mixed.npy");
        assertNotNull(input);
        return input;
    }
}
