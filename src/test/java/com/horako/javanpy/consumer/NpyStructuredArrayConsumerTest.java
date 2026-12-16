package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyArray;
import com.horako.javanpy.NpyReadOptions;
import com.horako.javanpy.NpyReader;
import com.horako.javanpy.NpyRecord;
import com.horako.javanpy.NpyStructuredArray;
import com.horako.javanpy.NpyVersion;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredArrayConsumerTest {
    @Test
    void subarrayColumnsAndSnapshotsAreUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v2_subarray_profiles.npy")) {
            assertNotNull(input);
            NpyStructuredArray profiles = NpyReader.readStructured(input);
            NpyArray embeddings = profiles.field("embedding");
            assertSame(embeddings, profiles.field("embedding"));
            assertEquals(List.of(2L, 128L), embeddings.shape());
            assertEquals(-255f, embeddings.getFloat(1, 127));
            NpyRecord profile = profiles.getRecord(1);
            assertEquals(456, profile.getLong("profile_id"));
            assertEquals(List.of(128L), profile.field("embedding").shape());
            assertEquals(-255f, profile.field("embedding").getFloat(127));
        }
    }

    @Test
    void calibrationColumnsAndSnapshotsAreUsableOutsideLibraryPackage(@TempDir Path temp) throws IOException {
        Path path = temp.resolve("calibration.npy");
        try (InputStream input = fixture()) {
            Files.copy(input, path);
        }
        NpyStructuredArray lookup = NpyReader.readStructured(path);
        assertEquals(NpyVersion.V1_0, lookup.version());
        assertEquals(List.of(2001L), lookup.shape());
        assertEquals(1, lookup.rank());
        assertEquals(2001, lookup.elementCount());
        assertFalse(lookup.fortranOrder());
        assertSame(lookup.dtype(), lookup.header().dtype());
        NpyArray column = lookup.field("xp");
        assertSame(column, lookup.field("xp"));
        assertEquals("<f8", column.header().descr());
        assertEquals(lookup.shape(), column.shape());
        double[] xp = column.toDoubleArray();
        double[] fp = lookup.field("fp").toDoubleArray();
        for (int i = 0; i < xp.length; i++) {
            assertEquals(i / 2000.0, xp[i]);
            assertEquals(xp[i] * xp[i], fp[i]);
        }
        NpyRecord record = lookup.getRecord(1000);
        xp[1000] = -1;
        assertEquals(0.5, record.getDouble("xp"));
        assertEquals(0.25, record.getDouble("fp"));
        assertEquals(1, NpyReader.readStructured(path, NpyReadOptions.DEFAULT).field("xp").getDouble(2000));
        try (InputStream input = fixture()) {
            assertEquals(1, NpyReader.readStructured(input).field("fp").getDouble(2000));
        }
        try (InputStream input = fixture()) {
            assertEquals(1, NpyReader.readStructured(input, new NpyReadOptions(true)).field("fp").getDouble(2000));
        }
        NpyReadOptions budget = NpyReadOptions.builder().preserveStringPadding(true)
                .maxEagerAllocationBytes(32_048).build();
        NpyStructuredArray limited = NpyReader.readStructured(path, budget);
        assertEquals(0.25, limited.getRecord(1000).getDouble("fp"));
        try (InputStream input = fixture()) {
            assertEquals(1, NpyReader.readStructured(input, budget).field("xp").getDouble(2000));
        }
        NpyReadOptions insufficient = new NpyReadOptions(true, 32_047);
        assertThrows(IOException.class, () -> NpyReader.readStructured(path, insufficient));
    }

    private static InputStream fixture() {
        InputStream input = NpyStructuredArrayConsumerTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_calibration.npy");
        assertNotNull(input);
        return input;
    }
}
