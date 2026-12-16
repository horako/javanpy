package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.util.Arrays;
import java.util.List;
import java.util.NoSuchElementException;

/**
 * A single-use, non-thread-safe reader of rank-one structured arrays with scalar
 * and fixed-size subarray numeric/string fields,
 * opened by {@link NpyReader#openStructured(InputStream)} or its path overloads.
 * Records are independent immutable snapshots in physical file order.
 *
 * <p>No buffering, seeking or read-ahead is introduced. Caller-owned streams are
 * never closed. Path-owned streams must be closed even after exhaustion or failure.
 * Early close does not drain the payload. Metadata remains available after close
 * or failure.</p>
 *
 * <p>I/O failures propagate unchanged and permanently invalidate the reader.
 * Subsequent reads and {@link #hasNext()} throw {@link IllegalStateException}
 * with the original failure as cause, including after close. Retained decoding
 * workspace does not scale with array length or padding. Each snapshot owns its
 * subarray storage. Zero-byte records are counted from the shape and consume no
 * stream bytes.</p>
 */
public final class NpyStructuredReader implements AutoCloseable {
    // Keep headroom for JVM array headers; this is not a heap budget.
    private static final int MAX_SUBARRAY_LENGTH = Integer.MAX_VALUE - 8;

    private final InputStream input;
    private final boolean ownsInput;
    private final NpyVersion version;
    private final NpyStructuredHeader header;
    private final long elementCount;
    private final NpyReadOptions options;
    private final boolean hasByteStrings;
    private final boolean hasUnicode;
    private final SubarrayLayout[] subarrays;
    private byte[] scratch;
    private byte[] unicodeScratch;
    private long[] values;
    private byte[][] byteValues;
    private String[] stringValues;
    private long remaining;
    private IOException failure;
    private boolean closed;

    private NpyStructuredReader(InputStream input, boolean ownsInput, NpyVersion version,
                                NpyStructuredHeader header, long count, NpyReadOptions options,
                                boolean hasByteStrings, boolean hasUnicode, SubarrayLayout[] subarrays) {
        this.input = input;
        this.ownsInput = ownsInput;
        this.version = version;
        this.header = header;
        this.elementCount = count;
        this.remaining = count;
        this.options = options;
        this.hasByteStrings = hasByteStrings;
        this.hasUnicode = hasUnicode;
        this.subarrays = subarrays;
    }

    static NpyStructuredReader initialize(InputStream input, boolean ownsInput, NpyReadOptions options)
            throws IOException {
        return initialize(input, ownsInput, options, true);
    }

    static NpyStructuredReader initializeEager(InputStream input, NpyReadOptions options) throws IOException {
        return initialize(input, false, options, false);
    }

    private static NpyStructuredReader initialize(InputStream input, boolean ownsInput, NpyReadOptions options,
                                                  boolean allowSubarrays) throws IOException {
        NpyVersion version = NpyFormat.readVersion(input);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input, version);
        List<NpyStructuredField> fields = header.dtype().fields();
        if (!allowSubarrays) {
            for (NpyStructuredField field : fields) {
                if (field.isSubarray()) {
                    throw new IOException("Eager structured subarray value reading is not supported: " + field.name());
                }
            }
        }
        if (header.shape().size() != 1) {
            throw new IOException("Structured value reading supports rank-one arrays only");
        }
        long count = header.shape().getFirst();
        boolean hasByteStrings = false;
        boolean hasUnicode = false;
        SubarrayLayout[] subarrays = null;
        for (int i = 0; i < fields.size(); i++) {
            NpyStructuredField field = fields.get(i);
            if (field.isSubarray()) {
                if (count != 0) {
                    if (subarrays == null) {
                        subarrays = new SubarrayLayout[fields.size()];
                    }
                    subarrays[i] = SubarrayLayout.check(field);
                }
                continue;
            }
            try {
                NpyStringDecoder.validateWidth(field.dtype(), count);
            } catch (IllegalArgumentException exception) {
                throw new IOException("Unsupported structured field " + field.name() + ": "
                        + exception.getMessage(), exception);
            }
            hasByteStrings |= field.dtype().kind() == NpyDType.Kind.BYTE_STRING;
            hasUnicode |= field.dtype().kind() == NpyDType.Kind.UNICODE;
        }
        long width = header.dtype().itemWidthBytes();
        if (width != 0 && count > Long.MAX_VALUE / width) {
            throw new IOException("Structured NPY payload size exceeds the supported long range");
        }
        return new NpyStructuredReader(input, ownsInput, version, header, count,
                options, hasByteStrings, hasUnicode, subarrays);
    }

    private record SubarrayLayout(int length, long width, long[] strides) {
        private static SubarrayLayout check(NpyStructuredField field) throws IOException {
            List<Long> shape = field.subarrayShape();
            long[] strides = new long[shape.size()];
            long length = shape.contains(0L) ? 0 : 1;
            if (length != 0) {
                for (int axis = strides.length - 1; axis >= 0; axis--) {
                    strides[axis] = length;
                    // Field metadata has already checked the complete product.
                    length = Math.multiplyExact(length, shape.get(axis));
                }
            }
            long width = field.itemWidthBytes();
            if (length > MAX_SUBARRAY_LENGTH
                    || (field.dtype().kind() == NpyDType.Kind.BYTE_STRING && width > MAX_SUBARRAY_LENGTH)) {
                throw new IOException("Structured subarray field " + field.name()
                        + " exceeds Java backing-storage capacity");
            }
            try {
                NpyStringDecoder.validateWidth(field.dtype(), length);
            } catch (IllegalArgumentException exception) {
                throw new IOException("Unsupported structured field " + field.name() + ": "
                        + exception.getMessage(), exception);
            }
            return new SubarrayLayout((int) length, width, strides);
        }
    }

    /** Returns the format version, including after failure or close. */
    public NpyVersion version() {
        return version;
    }

    /** Returns immutable header metadata, including after failure or close. */
    public NpyStructuredHeader header() {
        return header;
    }

    /** Returns the structured layout, including offsets and complete record width. */
    public NpyStructuredDType dtype() {
        return header.dtype();
    }

    /** Returns immutable shape dimensions, including after failure or close. */
    public List<Long> shape() {
        return header.shape();
    }

    /** Returns the number of dimensions; currently always one. */
    public int rank() {
        return shape().size();
    }

    /** Returns the declared record count, not the remaining count. */
    public long elementCount() {
        return elementCount;
    }

    /** Returns the declared storage order; rank-one physical order is unchanged. */
    public boolean fortranOrder() {
        return header.fortranOrder();
    }

    NpyReadOptions options() {
        return options;
    }

    /** Copies a completed S field without exposing reusable reader storage. */
    void copyByteString(int field, byte[] destination, int offset) {
        byte[] bytes = byteValues[field];
        System.arraycopy(bytes, 0, destination, offset, bytes.length);
    }

    /** Returns an immutable completed U field without stream I/O. */
    String unicodeValue(int field) {
        return stringValues[field];
    }

    /**
     * Checks the remaining declared count without I/O, not payload completeness.
     *
     * @throws IllegalStateException if closed or a previous read failed
     */
    public boolean hasNext() {
        ensureUsable();
        return remaining > 0;
    }

    /**
     * Reads one whole record, including padding, and returns an independent snapshot.
     * No partial record is returned and the count advances only after complete success.
     *
     * @throws IllegalStateException if closed or a previous read failed
     * @throws NoSuchElementException if the declared records are exhausted
     * @throws java.io.EOFException if any field or padding bytes are truncated
     * @throws IOException if reading fails or a U field contains an invalid Unicode
     * scalar value; the original failure invalidates this reader
     */
    public NpyRecord readRecord() throws IOException {
        ensureReadable();
        NpyArray[] fields = subarrays == null ? null : new NpyArray[subarrays.length];
        readRecordInto(fields);
        return new NpyRecord(version, dtype(), values, byteValues, stringValues, options, fields);
    }

    /** Returns reusable completed-record workspace, valid until the next read. */
    long[] readRecordBits() throws IOException {
        ensureReadable();
        if (subarrays != null) {
            throw new IllegalStateException("Scalar record workspace cannot hold subarrays");
        }
        readRecordInto(null);
        return values;
    }

    private void ensureReadable() {
        ensureUsable();
        if (remaining == 0) {
            throw new NoSuchElementException("Structured NPY payload is exhausted");
        }
    }

    private void readRecordInto(NpyArray[] projections) throws IOException {
        if (values == null) {
            values = new long[dtype().fields().size()];
            scratch = new byte[Long.BYTES];
            if (hasByteStrings) {
                byteValues = new byte[values.length][];
            }
            if (hasUnicode) {
                stringValues = new String[values.length];
            }
        }
        try {
            long offset = 0;
            List<NpyStructuredField> fields = dtype().fields();
            for (int i = 0; i < fields.size(); i++) {
                NpyStructuredField field = fields.get(i);
                readPadding(offset, field.offsetBytes());
                if (field.isSubarray()) {
                    SubarrayLayout layout = subarrays[i];
                    projections[i] = readSubarray(field, layout);
                    offset = field.offsetBytes() + layout.width();
                    continue;
                }
                NpyDType type = field.dtype();
                int width = (int) type.itemWidthBytes();
                switch (type.kind()) {
                    case BYTE_STRING -> {
                        if (byteValues[i] == null) {
                            byteValues[i] = new byte[width];
                        }
                        NpyStringDecoder.readBytesInto(input, byteValues[i], 0, width,
                                dtype().itemWidthBytes(), field.offsetBytes());
                    }
                    case UNICODE -> stringValues[i] = NpyStringDecoder.readUnicode(input, type,
                            dtype().itemWidthBytes(), field.offsetBytes());
                    default -> {
                        NpyNumericDecoder.readFully(input, scratch, 0, width,
                                dtype().itemWidthBytes(), field.offsetBytes());
                        values[i] = NpyNumericDecoder.bits(scratch, 0, width,
                                NpyNumericDecoder.isLittleEndian(type.byteOrder()));
                    }
                }
                offset = field.offsetBytes() + width;
            }
            readPadding(offset, dtype().itemWidthBytes());
            remaining--;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
    }

    private NpyArray readSubarray(NpyStructuredField field, SubarrayLayout layout) throws IOException {
        NpyDType type = field.dtype();
        int length = layout.length();
        Object storage = NpyStructuredStorage.allocate(type, length);
        if (layout.width() != 0) {
            int width = Math.toIntExact(type.itemWidthBytes());
            long recordWidth = dtype().itemWidthBytes();
            long start = field.offsetBytes();
            switch (type.kind()) {
                case BYTE_STRING -> NpyStringDecoder.readBytesInto(input, (byte[]) storage, 0,
                        Math.toIntExact(layout.width()), recordWidth, start);
                case UNICODE -> {
                    if (unicodeScratch == null) {
                        unicodeScratch = new byte[8192];
                    }
                    String[] strings = (String[]) storage;
                    for (int i = 0; i < length; i++) {
                        strings[i] = NpyStringDecoder.readUnicode(input, type, recordWidth,
                                start + (long) i * width, unicodeScratch);
                    }
                }
                default -> {
                    boolean littleEndian = NpyNumericDecoder.isLittleEndian(type.byteOrder());
                    for (int i = 0; i < length; i++) {
                        NpyNumericDecoder.readFully(input, scratch, 0, width,
                                recordWidth, start + (long) i * width);
                        NpyStructuredStorage.storeNumeric(storage, i,
                                NpyNumericDecoder.bits(scratch, 0, width, littleEndian));
                    }
                }
            }
        } else if (type.kind() == NpyDType.Kind.UNICODE) {
            Arrays.fill((String[]) storage, "");
        }
        return NpyArray.fromOwnedColumn(version, type, field.subarrayShape(), false,
                length, layout.strides(), storage, options);
    }

    private void readPadding(long offset, long end) throws IOException {
        while (offset < end) {
            int length = (int) Math.min(scratch.length, end - offset);
            NpyNumericDecoder.readFully(input, scratch, 0, length, dtype().itemWidthBytes(), offset);
            offset += length;
        }
    }

    /**
     * Closes an owned stream once without draining. Caller-owned streams stay open.
     * A close failure identical to an already propagated read failure is not thrown
     * again, preventing try-with-resources self-suppression. Distinct failures propagate.
     *
     * @throws IOException if closing an owned stream fails with a distinct exception
     */
    @Override
    public void close() throws IOException {
        if (!closed) {
            closed = true;
            if (ownsInput) {
                try {
                    input.close();
                } catch (IOException exception) {
                    if (exception != failure) {
                        throw exception;
                    }
                }
            }
        }
    }

    private void ensureUsable() {
        if (closed) {
            throw new IllegalStateException("Structured NPY reader is closed", failure);
        }
        if (failure != null) {
            throw new IllegalStateException("Structured NPY reader cannot be used after a read failure", failure);
        }
    }
}
