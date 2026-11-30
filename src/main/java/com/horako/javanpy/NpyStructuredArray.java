package com.horako.javanpy;

import java.io.IOException;
import java.util.List;

/**
 * An immutable eager rank-one numeric/string structured array in physical record order.
 * Field projections are existing immutable {@link NpyArray} instances, not copies.
 * Their scalar headers are derived metadata, not the original structured header.
 *
 * <p>Eager loading has no aggregate allocation limit by default. A finite
 * {@link NpyReadOptions#maxEagerAllocationBytes()} budget counts native-width
 * numeric columns, flat S bytes, conservative U reference/object/content
 * estimates, shared strides and decoder workspace collectively. Parsed/derived
 * metadata, unreserved JVM overhead and caller-requested exports, snapshots and
 * charset conversions are excluded. Array capacities and per-element string
 * limits always apply. Neither unlimited loading nor a budget guarantees
 * available heap; {@link OutOfMemoryError} is not caught.</p>
 */
public final class NpyStructuredArray {
    private final NpyVersion version;
    private final NpyStructuredHeader header;
    private final long elementCount;
    private final long[] strides;
    private final NpyArray[] fields;
    private final NpyReadOptions options;

    private NpyStructuredArray(NpyVersion version, NpyStructuredHeader header, long count,
                               long[] strides, NpyArray[] fields, NpyReadOptions options) {
        this.version = version;
        this.header = header;
        this.elementCount = count;
        this.strides = strides;
        this.fields = fields;
        this.options = options;
    }

    static NpyStructuredArray read(NpyStructuredReader reader) throws IOException {
        NpyStructuredDType dtype = reader.dtype();
        int length = checkedLength(dtype, reader.elementCount(), reader.rank(), reader.options());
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
                case BYTE_STRING -> new byte[Math.toIntExact(length * type.itemWidthBytes())];
                case UNICODE -> new String[length];
                default -> throw new IllegalArgumentException("Unsupported structured field dtype");
            };
        }
        for (int row = 0; row < length; row++) {
            long[] bits = reader.readRecordBits();
            for (int field = 0; field < columns.length; field++) {
                NpyDType type = dtype.fields().get(field).dtype();
                switch (type.kind()) {
                    case BYTE_STRING -> reader.copyByteString(field, (byte[]) columns[field],
                            (int) (row * type.itemWidthBytes()));
                    case UNICODE -> ((String[]) columns[field])[row] = reader.unicodeValue(field);
                    default -> store(columns[field], row, bits[field]);
                }
            }
        }
        NpyArray[] fields = new NpyArray[columns.length];
        for (int field = 0; field < fields.length; field++) {
            fields[field] = NpyArray.fromOwnedColumn(reader.version(), dtype.fields().get(field).dtype(),
                    reader.shape(), reader.fortranOrder(), length, strides, columns[field], reader.options());
        }
        return new NpyStructuredArray(reader.version(), reader.header(), length, strides, fields, reader.options());
    }

    static int checkedLength(NpyStructuredDType dtype, long count, int rank) throws IOException {
        return checkedLength(dtype, count, rank, NpyReadOptions.DEFAULT);
    }

    static int checkedLength(NpyStructuredDType dtype, long count, int rank, NpyReadOptions options)
            throws IOException {
        if (rank != 1 || count < 0 || count > Integer.MAX_VALUE) {
            throw new IOException("Eager structured array requires rank one and a nonnegative Java-array-sized count");
        }
        if (count != 0 && dtype.itemWidthBytes() > Long.MAX_VALUE / count) {
            throw new IOException("Structured NPY payload size exceeds the supported long range");
        }
        for (NpyStructuredField field : dtype.fields()) {
            NpyDType type = field.dtype();
            try {
                NpyStringDecoder.validateWidth(type, count);
            } catch (IllegalArgumentException exception) {
                throw new IOException("Unsupported structured field " + field.name() + ": "
                        + exception.getMessage(), exception);
            }
            if (count == 0) {
                continue;
            }
            long width = type.itemWidthBytes();
            if (type.kind() == NpyDType.Kind.BYTE_STRING && width > Integer.MAX_VALUE / count) {
                throw new IOException("Eager structured S field " + field.name()
                        + " exceeds flat Java backing-storage capacity");
            }
            if (type.kind() == NpyDType.Kind.UNICODE) {
                NpyStringDecoder.checkedStringLength(width / Integer.BYTES * 2);
            }
        }
        if (options.maxEagerAllocationBytes() != Long.MAX_VALUE) {
            checkAllocationBudget(dtype, count, rank, options.maxEagerAllocationBytes());
        }
        return (int) count;
    }

    private static void checkAllocationBudget(NpyStructuredDType dtype, long count, int rank, long budget)
            throws IOException {
        try {
            long fixed = Math.multiplyExact((long) rank, Long.BYTES);
            long bytesPerRecord = 0;
            long byteStaging = 0;
            long unicodeWorkspace = 0;
            boolean hasBytes = false;
            boolean hasUnicode = false;
            for (NpyStructuredField field : dtype.fields()) {
                NpyDType type = field.dtype();
                boolean bytes = type.kind() == NpyDType.Kind.BYTE_STRING;
                boolean unicode = type.kind() == NpyDType.Kind.UNICODE;
                if (bytes || unicode) {
                    fixed = Math.addExact(fixed, NpyStringDecoder.EAGER_ARRAY_BYTES);
                }
                if (count == 0) {
                    continue;
                }
                long width = type.itemWidthBytes();
                long storage = width;
                if (bytes) {
                    byteStaging = Math.addExact(byteStaging, width);
                    hasBytes = true;
                } else if (unicode) {
                    storage = Math.addExact(width, NpyStringDecoder.EAGER_UNICODE_VALUE_BYTES);
                    unicodeWorkspace = Math.max(unicodeWorkspace, NpyStringDecoder.unicodeWorkspaceBytes(width));
                    hasUnicode = true;
                }
                bytesPerRecord = Math.addExact(bytesPerRecord, storage);
            }
            if (count != 0) {
                long references = Math.multiplyExact((long) dtype.fields().size(), Long.BYTES);
                fixed = Math.addExact(fixed, Math.addExact(references, Long.BYTES));
                if (hasBytes) {
                    fixed = Math.addExact(fixed, Math.addExact(references, byteStaging));
                }
                if (hasUnicode) {
                    fixed = Math.addExact(fixed, Math.addExact(references, unicodeWorkspace));
                }
            }
            long total = Math.addExact(fixed, Math.multiplyExact(count, bytesPerRecord));
            if (total > budget) {
                throw new IOException("Estimated eager structured allocation of " + total
                        + " bytes exceeds configured limit of " + budget + " bytes");
            }
        } catch (ArithmeticException exception) {
            throw new IOException("Eager structured allocation size exceeds the supported long range", exception);
        }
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
        byte[][] bytes = null;
        String[] strings = null;
        for (int field = 0; field < fields.length; field++) {
            switch (fields[field].dtype().kind()) {
                case BYTE_STRING -> {
                    if (bytes == null) {
                        bytes = new byte[fields.length][];
                    }
                    bytes[field] = fields[field].getBytes(element);
                }
                case UNICODE -> {
                    if (strings == null) {
                        strings = new String[fields.length];
                    }
                    strings[field] = fields[field].getString(element);
                }
                default -> bits[field] = fields[field].numericBits(element);
            }
        }
        return new NpyRecord(dtype(), bits, bytes, strings, options);
    }
}
