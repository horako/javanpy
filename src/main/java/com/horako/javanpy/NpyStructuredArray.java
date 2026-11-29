package com.horako.javanpy;

import java.io.IOException;
import java.util.List;

/**
 * An immutable eager rank-one numeric structured array in physical record order.
 * Field projections are existing immutable {@link NpyArray} instances, not copies.
 * Their scalar headers are derived metadata, not the original structured header.
 *
 * <p>Native-width column content, shared strides and primitive decoder workspace
 * must fit one aggregate 256 MiB budget. Parsed metadata, JVM object/array overhead
 * and caller-requested exports/snapshots are excluded. This does not guarantee
 * available heap; {@link OutOfMemoryError} is not caught.</p>
 */
public final class NpyStructuredArray {
    private final NpyVersion version;
    private final NpyStructuredHeader header;
    private final long elementCount;
    private final long[] strides;
    private final NpyArray[] fields;

    private NpyStructuredArray(NpyVersion version, NpyStructuredHeader header, long count,
                               long[] strides, NpyArray[] fields) {
        this.version = version;
        this.header = header;
        this.elementCount = count;
        this.strides = strides;
        this.fields = fields;
    }

    static NpyStructuredArray read(NpyStructuredReader reader) throws IOException {
        NpyStructuredDType dtype = reader.dtype();
        int length = checkedLength(dtype, reader.elementCount(), reader.rank());
        long[] strides = {length == 0 ? 0 : 1};
        Object[] columns = new Object[dtype.fields().size()];
        for (int field = 0; field < columns.length; field++) {
            NpyDType type = dtype.fields().get(field).dtype();
            columns[field] = switch (type.kind()) {
                case SIGNED_INTEGER, UNSIGNED_INTEGER -> switch ((int) type.itemWidthBytes()) {
                    case 1 -> new byte[length];
                    case 2 -> new short[length];
                    case 4 -> new int[length];
                    case 8 -> new long[length];
                    default -> throw new IllegalArgumentException("Unsupported integer field width");
                };
                case FLOAT -> type.itemWidthBytes() == Float.BYTES ? new float[length] : new double[length];
                default -> throw new IllegalArgumentException("Unsupported structured field dtype");
            };
        }
        for (int row = 0; row < length; row++) {
            long[] bits = reader.readRecordBits();
            for (int field = 0; field < columns.length; field++) {
                store(columns[field], row, bits[field]);
            }
        }
        NpyArray[] fields = new NpyArray[columns.length];
        for (int field = 0; field < fields.length; field++) {
            fields[field] = NpyArray.fromOwnedNumericColumn(reader.version(), dtype.fields().get(field).dtype(),
                    reader.shape(), reader.fortranOrder(), length, strides, columns[field]);
        }
        return new NpyStructuredArray(reader.version(), reader.header(), length, strides, fields);
    }

    static int checkedLength(NpyStructuredDType dtype, long count, int rank) throws IOException {
        if (rank != 1 || count < 0 || count > Integer.MAX_VALUE) {
            throw allocationLimit();
        }
        long bytesPerRecord = 0;
        try {
            for (NpyStructuredField field : dtype.fields()) {
                bytesPerRecord = Math.addExact(bytesPerRecord, field.dtype().itemWidthBytes());
            }
        } catch (ArithmeticException exception) {
            throw new IOException("Structured field storage size exceeds the supported long range", exception);
        }
        if (count != 0 && dtype.itemWidthBytes() > Long.MAX_VALUE / count) {
            throw new IOException("Structured NPY payload size exceeds the supported long range");
        }
        long workspace = count == 0 ? 0 : (long) dtype.fields().size() * Long.BYTES + Long.BYTES;
        long available = NpyArray.MAX_ALLOCATION_BYTES - (long) rank * Long.BYTES - workspace;
        if (available < 0 || count > available / bytesPerRecord) {
            throw allocationLimit();
        }
        return (int) count;
    }

    private static IOException allocationLimit() {
        return new IOException("Eager structured array exceeds rank-one, Java backing-storage "
                + "or aggregate 256 MiB allocation limit");
    }

    private static void store(Object column, int row, long bits) {
        switch (column) {
            case byte[] values -> values[row] = (byte) bits;
            case short[] values -> values[row] = (short) bits;
            case int[] values -> values[row] = (int) bits;
            case long[] values -> values[row] = bits;
            case float[] values -> values[row] = NpyNumericDecoder.floatFromBits(bits);
            case double[] values -> values[row] = NpyNumericDecoder.doubleFromBits(bits);
            default -> throw new IllegalStateException("Invalid numeric column storage");
        }
    }

    /** Returns the NPY format version. */
    public NpyVersion version() { return version; }

    /** Returns the original immutable structured header. */
    public NpyStructuredHeader header() { return header; }

    /** Returns the original structured dtype, including offsets and padding. */
    public NpyStructuredDType dtype() { return header.dtype(); }

    /** Returns the immutable parent shape. */
    public List<Long> shape() { return header.shape(); }

    /** Returns the number of dimensions; currently always one. */
    public int rank() { return strides.length; }

    /** Returns the record count, including zero for empty arrays. */
    public long elementCount() { return elementCount; }

    /** Returns the parent's declared physical storage order. */
    public boolean fortranOrder() { return header.fortranOrder(); }

    /**
     * Returns the existing immutable scalar column, without copying its content.
     * The column's scalar header is derived from the field dtype and parent shape/order.
     *
     * @throws NullPointerException if fieldName is null
     * @throws IllegalArgumentException if the exact field name is unknown
     */
    public NpyArray field(String fieldName) {
        return fields[dtype().fieldIndex(fieldName)];
    }

    /**
     * Constructs an independent immutable record snapshot at the logical coordinates.
     * No record objects are allocated during eager loading.
     *
     * @throws NullPointerException if indices is null
     * @throws IllegalArgumentException if the number of indices differs from rank
     * @throws IndexOutOfBoundsException if any coordinate is outside its dimension
     */
    public NpyRecord getRecord(long... indices) {
        int element = NpyArray.offset(shape(), strides, indices);
        long[] bits = new long[fields.length];
        for (int field = 0; field < fields.length; field++) {
            bits[field] = fields[field].numericBits(element);
        }
        return new NpyRecord(dtype(), bits);
    }
}
