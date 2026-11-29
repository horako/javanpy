package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyReadOptions;
import com.horako.javanpy.NpyReader;
import com.horako.javanpy.NpyRecord;
import com.horako.javanpy.NpyStructuredReader;
import com.horako.javanpy.NpyStructuredArray;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.MalformedInputException;
import java.nio.charset.StandardCharsets;

import static org.junit.jupiter.api.Assertions.*;

class NpyStructuredStringConsumerTest {
    @Test
    void eagerMixedColumnsAndRecordSnapshotsUseOnlyExistingPublicApis() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v3_string_columns.npy")) {
            assertNotNull(input);
            NpyStructuredArray array = NpyReader.readStructured(input);
            assertSame(array.field("city"), array.field("city"));
            assertArrayEquals(new String[]{"P\u0159\u00edbram", "\ud83d\ude00\0Z", "Brno"},
                    array.field("city").toStringArray());
            assertArrayEquals(new byte[]{'A'}, array.field("short").getBytes(0));
            assertArrayEquals(new byte[]{'B', 'C'}, array.field("short").toBytesArray()[1]);
            assertEquals("P\u0159\u00ed", array.field("long").getString(StandardCharsets.UTF_8, 1));
            assertThrows(MalformedInputException.class,
                    () -> array.field("long").getString(StandardCharsets.UTF_8, 2));
            NpyRecord record = array.getRecord(0);
            record.getBytes("short")[0] = '!';
            array.field("long").toBytesArray()[0][0] = '!';
            assertEquals("A", record.getString("short", StandardCharsets.US_ASCII));
            assertEquals("K\0X", array.getRecord(0).getString("long", StandardCharsets.US_ASCII));
            assertEquals("\ud83d\ude00", record.getString("unicode_be"));
            assertEquals(7, record.getLong("population"));
        }
    }

    @Test
    void publicStringApiWorksOutsideLibraryPackageAndAfterReaderClose() throws IOException {
        NpyRecord retained;
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-structured/v1_string_values.npy")) {
            assertNotNull(input);
            try (NpyStructuredReader reader = NpyReader.openStructured(input, new NpyReadOptions(true))) {
                retained = reader.readRecord();
                assertArrayEquals(new byte[]{'A', 0, 'B', 0, 0, 0, 0, 0}, retained.getBytes("bytes"));
                assertEquals("A\0B\0\0\0\0\0", retained.getString("bytes", StandardCharsets.US_ASCII));
                assertEquals("A\0B", retained.getString("text_le"));
                assertEquals("\ud83d\ude00\0Z", retained.getString("text_be"));
                assertEquals(-1, retained.getLong("number"));
                assertEquals("P\u0159\u00ed\0\0\0",
                        reader.readRecord().getString("bytes", StandardCharsets.UTF_8));
                NpyRecord arbitrary = reader.readRecord();
                assertThrows(MalformedInputException.class,
                        () -> arbitrary.getString("bytes", StandardCharsets.UTF_8));
                assertFalse(reader.hasNext());
            }
        }
        byte[] exported = retained.getBytes("bytes");
        exported[0] = 'X';
        assertEquals('A', retained.getBytes("bytes")[0]);
        assertEquals("A\0B", retained.getString("text_le"));
        assertEquals("A\0B\0\0\0\0\0", retained.getString("bytes", StandardCharsets.US_ASCII));
        assertThrows(IllegalArgumentException.class, () -> retained.getString("bytes"));
        assertThrows(IllegalArgumentException.class, () -> retained.getBytes("text_le"));
    }
}
