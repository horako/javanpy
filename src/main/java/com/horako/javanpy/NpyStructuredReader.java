package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.util.List;
import java.util.NoSuchElementException;

/**
 * A single-use, non-thread-safe reader of rank-one numeric structured arrays,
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
 * workspace is proportional to field count, not padded record width.</p>
 */
public final class NpyStructuredReader implements AutoCloseable {
    private final InputStream input;
    private final boolean ownsInput;
    private final NpyVersion version;
    private final NpyStructuredHeader header;
    private final long elementCount;
    private byte[] scratch;
    private long[] values;
    private long remaining;
    private IOException failure;
    private boolean closed;

    private NpyStructuredReader(InputStream input, boolean ownsInput, NpyVersion version,
                                NpyStructuredHeader header, long count) {
        this.input = input;
        this.ownsInput = ownsInput;
        this.version = version;
        this.header = header;
        this.elementCount = count;
        this.remaining = count;
    }

    static NpyStructuredReader initialize(InputStream input, boolean ownsInput) throws IOException {
        NpyVersion version = NpyFormat.readVersion(input);
        NpyStructuredHeader header = NpyFormat.readStructuredHeader(input, version);
        if (header.shape().size() != 1) {
            throw new IOException("Structured value reading supports rank-one arrays only");
        }
        long count = header.shape().getFirst();
        if (count > Long.MAX_VALUE / header.dtype().itemWidthBytes()) {
            throw new IOException("Structured NPY payload size exceeds the supported long range");
        }
        return new NpyStructuredReader(input, ownsInput, version, header, count);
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
     * @throws IOException if reading fails; the original failure invalidates this reader
     */
    public NpyRecord readRecord() throws IOException {
        return new NpyRecord(dtype(), readRecordBits());
    }

    /** Returns reusable completed-record workspace, valid until the next read. */
    long[] readRecordBits() throws IOException {
        ensureUsable();
        if (remaining == 0) {
            throw new NoSuchElementException("Structured NPY payload is exhausted");
        }
        if (values == null) {
            values = new long[dtype().fields().size()];
            scratch = new byte[Long.BYTES];
        }
        try {
            long offset = 0;
            List<NpyStructuredField> fields = dtype().fields();
            for (int i = 0; i < fields.size(); i++) {
                NpyStructuredField field = fields.get(i);
                readPadding(offset, field.offsetBytes());
                NpyDType type = field.dtype();
                int width = (int) type.itemWidthBytes();
                NpyNumericDecoder.readFully(input, scratch, 0, width, dtype().itemWidthBytes(), field.offsetBytes());
                values[i] = NpyNumericDecoder.bits(scratch, 0, width,
                        NpyNumericDecoder.isLittleEndian(type.byteOrder()));
                offset = field.offsetBytes() + width;
            }
            readPadding(offset, dtype().itemWidthBytes());
            remaining--;
            return values;
        } catch (IOException exception) {
            failure = exception;
            throw exception;
        }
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
