package com.horako.javanpy;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.charset.Charset;
import java.nio.charset.CharsetDecoder;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * An immutable eager NPY array, with logical indexing and private storage in
 * physical file order. Instances are safe to share.
 *
 * <p>Accessors require an exactly compatible dtype; no lossy conversions are
 * performed. Compatibility is checked before indices. Null indices throw
 * {@link NullPointerException}, wrong rank throws {@link IllegalArgumentException},
 * and invalid coordinates throw {@link IndexOutOfBoundsException}. Scalars take
 * no indices; empty arrays have no valid coordinates.</p>
 *
 * <p>Exports are independent copies in physical order, not necessarily logical
 * C order. Scalar eager reads have no aggregate allocation budget by default.
 * A finite {@link NpyReadOptions#maxEagerAllocationBytes()} budget counts backing
 * content plus strides. Strings also reserve conservative reference, object/content
 * and decode-workspace estimates. Existing metadata and caller-requested
 * exports are excluded. Array capacities and per-element string limits always
 * apply. Neither unlimited loading nor a budget guarantees available heap;
 * {@link OutOfMemoryError} is not caught.</p>
 *
 * <p>Structured field projections have derived scalar headers and native-width
 * integer backing. Their allocation budget is enforced collectively by
 * {@link NpyStructuredArray}, not independently per field.</p>
 */
public final class NpyArray {
    private final NpyVersion version;
    private final NpyHeader header;
    private final NpyDType dtype;
    private final long elementCount;
    private final long[] strides;
    private final Object storage;
    private final NpyReadOptions options;

    private NpyArray(NpyVersion version, NpyHeader header, NpyDType dtype,
                     long elementCount, long[] strides, Object storage, NpyReadOptions options) {
        this.version = version;
        this.header = header;
        this.dtype = dtype;
        this.elementCount = elementCount;
        this.strides = strides;
        this.storage = storage;
        this.options = options;
    }

    /** Takes exclusive ownership of preflighted structured field storage; strides are shared read-only. */
    static NpyArray fromOwnedColumn(NpyVersion version, NpyDType dtype, List<Long> shape,
                                   boolean fortranOrder, long count, long[] strides, Object storage,
                                   NpyReadOptions options) {
        NpyHeader derivedHeader = new NpyHeader(dtype.descriptor(), fortranOrder, shape);
        return new NpyArray(version, derivedHeader, dtype, count, strides, storage, options);
    }

    /** Copies one contiguous row of a C-order structured subarray column. */
    NpyArray copyStructuredSubarray(int row, int length, List<Long> shape) {
        Object copy = NpyStructuredStorage.allocate(dtype, length);
        int start = row * length;
        int size = length;
        if (dtype.kind() == NpyDType.Kind.BYTE_STRING) {
            size = ((byte[]) copy).length;
            start = row * size;
        }
        System.arraycopy(storage, start, copy, 0, size);
        return fromOwnedColumn(version, dtype, shape, false, length,
                Arrays.copyOfRange(strides, 1, strides.length), copy, options);
    }

    static NpyArray read(NpyVersion version, NpyHeader header, NpyDType dtype,
                         long count, NpyValueDecoder decoder, NpyReadOptions options) throws IOException {
        int length = checkedLength(dtype, count, header.shape().size(), options);
        long[] strides = new long[header.shape().size()];
        // Empty shapes can have arbitrarily large dimensions; no stride is needed.
        if (count != 0) {
            long stride = 1;
            for (int i = 0; i < strides.length; i++) {
                int axis = header.fortranOrder() ? i : strides.length - 1 - i;
                strides[axis] = stride;
                stride = Math.multiplyExact(stride, header.shape().get(axis));
            }
        }
        Object storage = switch (dtype.kind()) {
            case SIGNED_INTEGER, UNSIGNED_INTEGER -> {
                long[] values = new long[length];
                boolean unsigned64 = dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER
                        && dtype.itemWidthBytes() == Long.BYTES;
                for (int i = 0; i < length; i++) {
                    values[i] = unsigned64 ? decoder.readUnsignedLongBits() : decoder.readLong();
                }
                yield values;
            }
            case FLOAT -> {
                if (dtype.itemWidthBytes() == Float.BYTES) {
                    float[] values = new float[length];
                    for (int i = 0; i < length; i++) {
                        values[i] = decoder.readFloat();
                    }
                    yield values;
                } else {
                    double[] values = new double[length];
                    for (int i = 0; i < length; i++) {
                        values[i] = decoder.readDouble();
                    }
                    yield values;
                }
            }
            case BOOLEAN -> {
                boolean[] values = new boolean[length];
                for (int i = 0; i < length; i++) {
                    values[i] = decoder.readBoolean();
                }
                yield values;
            }
            case BYTE_STRING -> {
                byte[] values = new byte[Math.toIntExact(count * dtype.itemWidthBytes())];
                for (int i = 0; i < length; i++) {
                    decoder.readBytesInto(values, (int) (i * dtype.itemWidthBytes()));
                }
                yield values;
            }
            case UNICODE -> {
                String[] values = new String[length];
                for (int i = 0; i < length; i++) {
                    values[i] = decoder.readString();
                }
                yield values;
            }
        };
        return new NpyArray(version, header, dtype, count, strides, storage, options);
    }

    static int checkedLength(NpyDType dtype, long count, int rank) throws IOException {
        return checkedLength(dtype, count, rank, NpyReadOptions.DEFAULT);
    }

    static int checkedLength(NpyDType dtype, long count, int rank, NpyReadOptions options) throws IOException {
        if (count < 0 || count > Integer.MAX_VALUE || rank < 0) {
            throw new IOException("Eager array exceeds Java backing-storage capacity or has an invalid rank");
        }
        long width = dtype.itemWidthBytes();
        if (count != 0 && width > Long.MAX_VALUE / count) {
            throw new IOException("NPY payload size exceeds the supported long range");
        }
        try {
            NpyStringDecoder.validateWidth(dtype, count);
        } catch (IllegalArgumentException exception) {
            throw new IOException(exception.getMessage(), exception);
        }
        if (dtype.kind() == NpyDType.Kind.BYTE_STRING && count != 0
                && width > Integer.MAX_VALUE / count) {
            throw new IOException("Eager byte-string array exceeds flat Java backing-storage capacity");
        }
        if (dtype.kind() == NpyDType.Kind.UNICODE && count != 0) {
            NpyStringDecoder.checkedStringLength(width / Integer.BYTES * 2);
        }

        if (options.maxEagerAllocationBytes() != Long.MAX_VALUE) {
            checkAllocationBudget(dtype, count, rank, options.maxEagerAllocationBytes());
        }
        return (int) count;
    }

    private static void checkAllocationBudget(NpyDType dtype, long count, int rank, long budget)
            throws IOException {
        try {
            long fixed = Math.multiplyExact((long) rank, Long.BYTES);
            long bytesPerElement = switch (dtype.kind()) {
                case SIGNED_INTEGER, UNSIGNED_INTEGER -> Long.BYTES;
                case FLOAT -> dtype.itemWidthBytes();
                case BOOLEAN -> 1;
                case BYTE_STRING, UNICODE -> 0;
            };
            if (dtype.kind() == NpyDType.Kind.BYTE_STRING || dtype.kind() == NpyDType.Kind.UNICODE) {
                // Reserve array/scratch overhead even for empty arrays, but no element workspace.
                fixed = Math.addExact(fixed, NpyStringDecoder.EAGER_ARRAY_BYTES);
                if (count != 0) {
                    long width = dtype.itemWidthBytes();
                    bytesPerElement = width;
                    if (dtype.kind() == NpyDType.Kind.UNICODE) {
                        bytesPerElement = Math.addExact(bytesPerElement, NpyStringDecoder.EAGER_UNICODE_VALUE_BYTES);
                        // Bound builder growth/inflation, copying, and the chunk buffer.
                        fixed = Math.addExact(fixed, NpyStringDecoder.unicodeWorkspaceBytes(width));
                    }
                }
            }
            long total = Math.addExact(fixed, Math.multiplyExact(count, bytesPerElement));
            if (total > budget) {
                throw new IOException("Estimated eager allocation of " + total
                        + " bytes exceeds configured limit of " + budget + " bytes");
            }
        } catch (ArithmeticException exception) {
            throw new IOException("Eager allocation size exceeds the supported long range", exception);
        }
    }

    /** Returns the NPY format version. */
    public NpyVersion version() { return version; }

    /** Returns the parsed scalar header, or derived header metadata for a structured field. */
    public NpyHeader header() { return header; }

    /** Returns the validated dtype, preserving its original descriptor. */
    public NpyDType dtype() { return dtype; }

    /** Returns the immutable dimensions; an empty list denotes a scalar. */
    public List<Long> shape() { return header.shape(); }

    /** Returns the number of dimensions. */
    public int rank() { return strides.length; }

    /** Returns the element count, including one for scalars and zero for empty arrays. */
    public long elementCount() { return elementCount; }

    /** Returns whether the payload is Fortran ordered. */
    public boolean fortranOrder() { return header.fortranOrder(); }

    /** Gets a signed integer or uint8/16/32 exactly. */
    public long getLong(long... indices) {
        requireLong();
        return integerValue(offset(indices));
    }

    /** Gets uint64 exactly, allocating a BigInteger only for this access. */
    public BigInteger getUnsignedLong(long... indices) {
        return NpyNumericDecoder.unsignedLongToBigInteger(getUnsignedLongBits(indices));
    }

    /** Gets the raw 64 bits of a uint64 as a signed Java long. */
    public long getUnsignedLongBits(long... indices) {
        requireUnsignedLong();
        return ((long[]) storage)[offset(indices)];
    }

    /** Gets a float32 without widening. */
    public float getFloat(long... indices) {
        require(NpyDType.Kind.FLOAT, Float.BYTES);
        return ((float[]) storage)[offset(indices)];
    }

    /** Gets a float64 without narrowing. */
    public double getDouble(long... indices) {
        require(NpyDType.Kind.FLOAT, Double.BYTES);
        return ((double[]) storage)[offset(indices)];
    }

    /** Gets a boolean; any nonzero encoded byte represents true. */
    public boolean getBoolean(long... indices) {
        require(NpyDType.Kind.BOOLEAN, 1);
        return ((boolean[]) storage)[offset(indices)];
    }

    /**
     * Copies one {@code S} value, removing trailing zero bytes unless padding
     * preservation was selected at read time. Embedded zero bytes are retained.
     */
    public byte[] getBytes(long... indices) {
        requireKind(NpyDType.Kind.BYTE_STRING);
        return copyBytes(offset(indices));
    }

    /**
     * Strictly decodes an {@code S} value using an explicit charset, after byte
     * padding handling. Each call uses a fresh decoder. Conversion failure does
     * not affect this immutable array or any stream.
     *
     * @throws NullPointerException if charset or indices is null
     * @throws java.nio.charset.CharacterCodingException if conversion fails
     * @throws IOException if the conservative decoded size exceeds 16 Mi UTF-16 code units
     */
    public String getString(Charset charset, long... indices) throws IOException {
        requireKind(NpyDType.Kind.BYTE_STRING);
        Objects.requireNonNull(charset, "charset");
        int element = offset(indices);
        CharsetDecoder decoder = NpyStringDecoder.byteStringDecoder(charset, dtype.itemWidthBytes());
        int start = (int) (element * dtype.itemWidthBytes());
        int length = byteStringLength(start);
        return NpyStringDecoder.decodeBytes(decoder, (byte[]) storage, start, length);
    }

    /** Gets a validated {@code U} value with trailing zero code-point slots removed. */
    public String getString(long... indices) {
        requireKind(NpyDType.Kind.UNICODE);
        return ((String[]) storage)[offset(indices)];
    }

    /** Deep-copies {@code S} values in physical file order, honoring the padding option. */
    public byte[][] toBytesArray() {
        requireKind(NpyDType.Kind.BYTE_STRING);
        byte[][] values = new byte[Math.toIntExact(elementCount)][];
        for (int i = 0; i < values.length; i++) {
            values[i] = copyBytes(i);
        }
        return values;
    }

    /** Copies immutable {@code U} values into an independent array in physical file order. */
    public String[] toStringArray() {
        requireKind(NpyDType.Kind.UNICODE);
        return ((String[]) storage).clone();
    }

    /** Copies signed integers or uint8/16/32 in physical file order. */
    public long[] toLongArray() {
        requireLong();
        if (storage instanceof long[] values) {
            return values.clone();
        }
        long[] values = new long[Math.toIntExact(elementCount)];
        for (int i = 0; i < values.length; i++) {
            values[i] = integerValue(i);
        }
        return values;
    }

    /** Copies raw uint64 bits in physical file order. */
    public long[] toUnsignedLongBitsArray() {
        requireUnsignedLong();
        return ((long[]) storage).clone();
    }

    /** Copies float32 values in physical file order. */
    public float[] toFloatArray() {
        require(NpyDType.Kind.FLOAT, Float.BYTES);
        return ((float[]) storage).clone();
    }

    /** Copies float64 values in physical file order. */
    public double[] toDoubleArray() {
        require(NpyDType.Kind.FLOAT, Double.BYTES);
        return ((double[]) storage).clone();
    }

    /** Copies boolean values in physical file order. */
    public boolean[] toBooleanArray() {
        require(NpyDType.Kind.BOOLEAN, 1);
        return ((boolean[]) storage).clone();
    }

    private byte[] copyBytes(int element) {
        int start = (int) (element * dtype.itemWidthBytes());
        return Arrays.copyOfRange((byte[]) storage, start, start + byteStringLength(start));
    }

    private int byteStringLength(int start) {
        return NpyStringDecoder.byteStringLength((byte[]) storage, start,
                Math.toIntExact(dtype.itemWidthBytes()), options.preserveStringPadding());
    }

    private int offset(long[] indices) {
        return offset(shape(), strides, indices);
    }

    static int offset(List<Long> shape, long[] strides, long[] indices) {
        Objects.requireNonNull(indices, "indices");
        if (indices.length != strides.length) {
            throw new IllegalArgumentException("Expected " + strides.length + " indices, received " + indices.length);
        }
        long offset = 0;
        for (int axis = 0; axis < indices.length; axis++) {
            long index = indices[axis];
            if (index < 0 || index >= shape.get(axis)) {
                throw new IndexOutOfBoundsException("Index " + index + " outside axis " + axis
                        + " of size " + shape.get(axis));
            }
            offset += index * strides[axis];
        }
        return Math.toIntExact(offset);
    }

    private long integerValue(int element) {
        if (storage instanceof long[] values) {
            return values[element];
        }
        long bits = integerBits(element);
        int width = (int) dtype.itemWidthBytes();
        return dtype.kind() == NpyDType.Kind.SIGNED_INTEGER
                ? NpyNumericDecoder.signedLong(bits, width) : NpyNumericDecoder.unsignedLong(bits, width);
    }

    private long integerBits(int element) {
        return switch (storage) {
            case byte[] values -> Byte.toUnsignedLong(values[element]);
            case short[] values -> Short.toUnsignedLong(values[element]);
            case int[] values -> Integer.toUnsignedLong(values[element]);
            case long[] values -> values[element];
            default -> throw new IllegalStateException("Invalid integer column storage");
        };
    }

    /** Reads raw numeric bits at an already validated physical index, without exporting storage. */
    long numericBits(int element) {
        return switch (dtype.kind()) {
            case SIGNED_INTEGER, UNSIGNED_INTEGER -> integerBits(element);
            case FLOAT -> dtype.itemWidthBytes() == Float.BYTES
                    ? Integer.toUnsignedLong(Float.floatToRawIntBits(((float[]) storage)[element]))
                    : Double.doubleToRawLongBits(((double[]) storage)[element]);
            default -> throw incompatible();
        };
    }

    private void requireLong() {
        if (dtype.kind() != NpyDType.Kind.SIGNED_INTEGER
                && !(dtype.kind() == NpyDType.Kind.UNSIGNED_INTEGER && dtype.itemWidthBytes() < Long.BYTES)) {
            throw incompatible();
        }
    }

    private void requireUnsignedLong() {
        require(NpyDType.Kind.UNSIGNED_INTEGER, Long.BYTES);
    }

    private void requireKind(NpyDType.Kind kind) {
        if (dtype.kind() != kind) {
            throw incompatible();
        }
    }

    private void require(NpyDType.Kind kind, long width) {
        if (dtype.kind() != kind || dtype.itemWidthBytes() != width) {
            throw incompatible();
        }
    }

    private IllegalArgumentException incompatible() {
        return new IllegalArgumentException("Incompatible access for dtype " + dtype.descriptor());
    }
}
