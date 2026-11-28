package com.horako.javanpy.consumer;

import com.horako.javanpy.NpyArray;
import com.horako.javanpy.NpyReadOptions;
import com.horako.javanpy.NpyReader;
import com.horako.javanpy.NpyVersion;
import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NpyArrayConsumerTest {
    @Test
    void eagerApiIsUsableOutsideLibraryPackage() throws IOException {
        try (InputStream input = getClass().getResourceAsStream(
                "/com/horako/javanpy/npy-header/v1_matrix_fortran.npy")) {
            assertNotNull(input);
            NpyArray array = NpyReader.read(input, NpyReadOptions.DEFAULT);
            assertEquals(NpyVersion.V1_0, array.version());
            assertEquals(List.of(2L, 3L), array.shape());
            assertEquals(2, array.rank());
            assertEquals(6, array.elementCount());
            assertTrue(array.fortranOrder());
            assertEquals("<i4", array.dtype().descriptor());
            assertEquals(array.shape(), array.header().shape());
            assertEquals(6, array.getLong(1, 2));
            assertArrayEquals(new long[]{1, 4, 2, 5, 3, 6}, array.toLongArray());
        }
    }

    @Test
    void floatingPointAccessAndExportsAreUsableOutsideLibraryPackage() throws IOException {
        NpyArray floats = valueFixture("float32_le.npy");
        assertEquals(1.5f, floats.getFloat(2));
        assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(floats.getFloat(1)));
        assertTrue(Float.isNaN(floats.getFloat(5)));
        float[] floatCopy = floats.toFloatArray();
        assertArrayEquals(new float[]{0f, -0f, 1.5f, Float.POSITIVE_INFINITY,
                Float.NEGATIVE_INFINITY, Float.NaN}, floatCopy);
        floatCopy[2] = 9;
        assertEquals(1.5f, floats.getFloat(2));

        NpyArray doubles = valueFixture("float64_be.npy");
        assertEquals(1.5, doubles.getDouble(2));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(doubles.getDouble(1)));
        assertTrue(Double.isNaN(doubles.getDouble(5)));
        double[] doubleCopy = doubles.toDoubleArray();
        assertArrayEquals(new double[]{0, -0.0, 1.5, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NaN}, doubleCopy);
        doubleCopy[2] = 9;
        assertEquals(1.5, doubles.getDouble(2));
    }

    @Test
    void booleanAccessAndExportsAreUsableOutsideLibraryPackage() throws IOException {
        NpyArray array = valueFixture("bool_noncanonical.npy");
        assertFalse(array.getBoolean(0));
        assertTrue(array.getBoolean(2));
        boolean[] copy = array.toBooleanArray();
        assertArrayEquals(new boolean[]{false, true, true, true}, copy);
        copy[2] = false;
        assertTrue(array.getBoolean(2));
    }

    @Test
    void unsigned64ExactAndRawAccessAreUsableOutsideLibraryPackage() throws IOException {
        NpyArray array = valueFixture("uint64_be.npy");
        long[] bits = {0, 1, Long.MAX_VALUE, Long.MIN_VALUE, -1};
        for (int i = 0; i < bits.length; i++) {
            assertEquals(bits[i], array.getUnsignedLongBits(i));
            assertEquals(new BigInteger(Long.toUnsignedString(bits[i])), array.getUnsignedLong(i));
        }
        long[] copy = array.toUnsignedLongBitsArray();
        assertArrayEquals(bits, copy);
        copy[4] = 0;
        assertEquals(-1, array.getUnsignedLongBits(4));
        assertEquals(BigInteger.ONE.shiftLeft(64).subtract(BigInteger.ONE), array.getUnsignedLong(4));
    }

    @Test
    void eagerStringAccessAndExportsAreUsableOutsideLibraryPackage() throws IOException {
        NpyArray bytes = valueFixture("bytes_s8.npy");
        assertArrayEquals(new byte[]{'A', 0, 'B'}, bytes.getBytes(1));
        assertEquals("A\0B", bytes.getString(StandardCharsets.UTF_8, 1));
        assertEquals("\u00e8", bytes.getString(StandardCharsets.ISO_8859_1, 2));
        byte[][] byteCopy = bytes.toBytesArray();
        byteCopy[1][0] = 'Z';
        assertEquals("A\0B", bytes.getString(StandardCharsets.US_ASCII, 1));
        NpyArray unicode = valueFixture("unicode_u8_be.npy");
        assertEquals("\ud83d\ude00", unicode.getString(3));
        String[] stringCopy = unicode.toStringArray();
        stringCopy[3] = "changed";
        assertEquals("\ud83d\ude00", unicode.getString(3));
        try (InputStream input = NpyArrayConsumerTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-values/bytes_s8.npy")) {
            assertNotNull(input);
            NpyArray padded = NpyReader.read(input, new NpyReadOptions(true));
            assertEquals(8, padded.getBytes(1).length);
            assertEquals("A\0B\0\0\0\0\0", padded.getString(StandardCharsets.US_ASCII, 1));
        }
    }

    private static NpyArray valueFixture(String name) throws IOException {
        try (InputStream input = NpyArrayConsumerTest.class.getResourceAsStream(
                "/com/horako/javanpy/npy-values/" + name)) {
            assertNotNull(input, name);
            return NpyReader.read(input);
        }
    }
}
