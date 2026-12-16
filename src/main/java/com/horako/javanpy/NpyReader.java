package com.horako.javanpy;

import java.io.IOException;
import java.io.InputStream;
import java.math.BigInteger;
import java.nio.charset.Charset;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;

/**
 * A single-use, non-thread-safe reader of numeric, boolean and fixed-width string NPY values.
 * Values are read sequentially in physical file order, without reordering
 * Fortran-order arrays. No bytes beyond the declared payload are consumed.
 *
 * <p>Caller-provided streams are never closed. A reader opened from a path owns
 * its stream and must be closed, including after exhaustion or a read failure.
 * Closing early does not drain the payload.</p>
 *
 * <p>Typed reads reject incompatible dtypes without consuming input. Compatibility
 * is checked before exhaustion. Truncated payloads raise {@link java.io.EOFException}.
 * After an I/O or decoding failure, subsequent reads and {@link #hasNext()} throw
 * {@link IllegalStateException} with the original failure as their cause,
 * including after close.
 * Metadata remains available after failure or close.</p>
 *
 * <p>Nonempty string arrays are limited to 16 MiB of encoded bytes per element.
 * Decoded strings are limited to 16 Mi UTF-16 code units, checked conservatively
 * using the charset's maximum expansion. String storage is allocated only when
 * reading a value, not when opening the reader.</p>
 */
public final class NpyReader implements AutoCloseable {
    private final InputStream input;
    private final boolean ownsInput;
    private final NpyVersion version;
    private final NpyHeader header;
    private final NpyDType dtype;
    private final NpyValueDecoder decoder;
    private boolean closed;

    private NpyReader(InputStream input, boolean ownsInput, NpyVersion version,
                      NpyHeader header, NpyDType dtype, NpyValueDecoder decoder) {
        this.input = input;
        this.ownsInput = ownsInput;
        this.version = version;
        this.header = header;
        this.dtype = dtype;
        this.decoder = decoder;
    }

    /** Opens a reader without taking ownership of the supplied stream. */
    public static NpyReader open(InputStream input) throws IOException {
        return open(input, NpyReadOptions.DEFAULT);
    }

    /**
     * Opens a reader without taking ownership of the supplied stream.
     * Initialization consumes the header but not the payload.
     * Eager allocation budgets are ignored; string padding options still apply.
     *
     * @throws NullPointerException if input or options is null
     * @throws IOException if the input is truncated, invalid, unsupported, or cannot be read
     */
    public static NpyReader open(InputStream input, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(options, "options");
        return initialize(input, false, options);
    }

    /** Opens a reader that owns the stream opened for the path. */
    public static NpyReader open(Path path) throws IOException {
        return open(path, NpyReadOptions.DEFAULT);
    }

    /**
     * Opens a reader that owns the stream opened for the path. If initialization
     * fails, the opened stream is closed.
     * Eager allocation budgets are ignored; string padding options still apply.
     *
     * @throws NullPointerException if path or options is null
     * @throws IOException if the input is truncated, invalid, unsupported, or cannot be read
     */
    public static NpyReader open(Path path, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(options, "options");
        InputStream input = Files.newInputStream(path);
        try {
            return initialize(input, true, options);
        } catch (IOException | RuntimeException | Error failure) {
            closeAfterFailure(input, failure);
            throw failure;
        }
    }

    /** Opens a rank-one structured reader without taking ownership of the stream. */
    public static NpyStructuredReader openStructured(InputStream input) throws IOException {
        return openStructured(input, NpyReadOptions.DEFAULT);
    }

    /**
     * Opens a rank-one numeric/string structured reader, including fixed-size
     * subarray fields, without consuming payload bytes. Options control S field
     * padding; eager allocation budgets are ignored.
     *
     * @throws NullPointerException if input or options is null
     * @throws IOException if the input is invalid, unsupported, truncated or cannot be read
     */
    public static NpyStructuredReader openStructured(InputStream input, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(options, "options");
        return NpyStructuredReader.initialize(input, false, options);
    }

    /** Opens a rank-one structured reader that owns the path's stream. */
    public static NpyStructuredReader openStructured(Path path) throws IOException {
        return openStructured(path, NpyReadOptions.DEFAULT);
    }

    /**
     * Opens a rank-one numeric/string structured reader, closing the owned stream
     * if initialization fails. Options control S field padding; eager budgets are ignored.
     *
     * @throws NullPointerException if path or options is null
     * @throws IOException if the input is invalid, unsupported, truncated or cannot be read
     */
    public static NpyStructuredReader openStructured(Path path, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(options, "options");
        InputStream input = Files.newInputStream(path);
        try {
            return NpyStructuredReader.initialize(input, true, options);
        } catch (IOException | RuntimeException | Error failure) {
            closeAfterFailure(input, failure);
            throw failure;
        }
    }

    /** Eagerly reads a rank-one numeric/string structured array without closing the supplied stream. */
    public static NpyStructuredArray readStructured(InputStream input) throws IOException {
        return readStructured(input, NpyReadOptions.DEFAULT);
    }

    /**
     * Eagerly reads numeric/S/U structured scalar-field columns; subarrays are
     * rejected before payload reads. A finite allocation budget is
     * checked collectively before backing allocation or payload reads; the default
     * has no aggregate limit and may exhaust the Java heap. Options also control S
     * padding. The caller's stream remains open on success and failure.
     *
     * @throws NullPointerException if input or options is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyStructuredArray readStructured(InputStream input, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(options, "options");
        try (NpyStructuredReader reader = NpyStructuredReader.initializeEager(input, options)) {
            return NpyStructuredArray.read(reader);
        }
    }

    /** Eagerly reads a rank-one structured array, closing the path's stream on every exit. */
    public static NpyStructuredArray readStructured(Path path) throws IOException {
        return readStructured(path, NpyReadOptions.DEFAULT);
    }

    /**
     * Eagerly reads numeric/S/U structured columns, closing the owned stream on success
     * or failure. Options control S padding and an optional aggregate eager allocation
     * budget across all columns. The default has no aggregate limit and may exhaust
     * the Java heap.
     *
     * @throws NullPointerException if path or options is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyStructuredArray readStructured(Path path, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(options, "options");
        InputStream input = Files.newInputStream(path);
        NpyStructuredArray array;
        try {
            array = readStructured(input, options);
        } catch (IOException | RuntimeException | Error failure) {
            closeAfterFailure(input, failure);
            throw failure;
        }
        input.close();
        return array;
    }

    private static void closeAfterFailure(InputStream input, Throwable failure) {
        try {
            input.close();
        } catch (IOException | RuntimeException | Error closeFailure) {
            if (failure != closeFailure) {
                failure.addSuppressed(closeFailure);
            }
        }
    }

    private static NpyReader initialize(InputStream input, boolean ownsInput, NpyReadOptions options) throws IOException {
        NpyVersion version = NpyFormat.readVersion(input);
        NpyHeader header = NpyFormat.readHeader(input, version);
        try {
            NpyDType dtype = NpyDType.parse(header.descr());
            long count = elementCount(header);
            NpyValueDecoder decoder = new NpyValueDecoder(input, dtype, count, options);
            return new NpyReader(input, ownsInput, version, header, dtype, decoder);
        } catch (IllegalArgumentException | ArithmeticException exception) {
            throw new IOException("Invalid or unsupported NPY array: " + exception.getMessage(), exception);
        }
    }

    private static long elementCount(NpyHeader header) {
        if (header.shape().contains(0L)) {
            return 0;
        }
        long count = 1;
        for (long dimension : header.shape()) {
            count = Math.multiplyExact(count, dimension);
        }
        return count;
    }

    /**
     * Reads a complete supported array without closing the supplied stream.
     * No buffering or read-ahead is introduced.
     *
     * @throws NullPointerException if input is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyArray read(InputStream input) throws IOException {
        return read(input, NpyReadOptions.DEFAULT);
    }

    /**
     * Reads a complete supported array without closing the supplied stream.
     * Options fix byte-string padding behavior for the returned array and an
     * optional conservative eager allocation budget, checked before backing
     * allocation or payload reads. The default has no aggregate budget.
     *
     * @throws NullPointerException if input or options is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyArray read(InputStream input, NpyReadOptions options) throws IOException {
        try (NpyReader reader = open(input, options)) {
            return NpyArray.read(reader.version, reader.header, reader.dtype,
                    elementCount(reader.header), reader.decoder, options);
        }
    }

    /**
     * Reads a complete supported array, closing the internally opened stream
     * on success or failure.
     *
     * @throws NullPointerException if path is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyArray read(Path path) throws IOException {
        return read(path, NpyReadOptions.DEFAULT);
    }

    /**
     * Reads a complete supported array, closing the internally opened stream
     * on success or failure. Options fix byte-string padding behavior and an
     * optional conservative eager allocation budget. The default has no
     * aggregate budget and may exhaust the Java heap.
     *
     * @throws NullPointerException if path or options is null
     * @throws IOException if reading fails or the array is unsupported or exceeds eager limits
     */
    public static NpyArray read(Path path, NpyReadOptions options) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(options, "options");
        InputStream input = Files.newInputStream(path);
        NpyArray array;
        try {
            array = read(input, options);
        } catch (IOException | RuntimeException | Error failure) {
            closeAfterFailure(input, failure);
            throw failure;
        }
        input.close();
        return array;
    }

    /** Returns the NPY format version, including after failure or close. */
    public NpyVersion version() {
        return version;
    }

    /** Returns the parsed header, including after failure or close. */
    public NpyHeader header() {
        return header;
    }

    /** Returns the validated dtype, including after failure or close. */
    public NpyDType dtype() {
        return dtype;
    }

    /**
     * Returns whether the declared payload contains another element, without I/O.
     * This does not establish that the payload is complete.
     *
     * @throws IllegalStateException if closed or a previous read failed
     */
    public boolean hasNext() {
        ensureOpen();
        return decoder.hasNext();
    }

    /**
     * Reads a signed integer or an unsigned integer of at most 32 bits.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public long readLong() throws IOException {
        ensureOpen();
        return decoder.readLong();
    }

    /**
     * Reads an unsigned 64-bit integer exactly.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public BigInteger readUnsignedLong() throws IOException {
        ensureOpen();
        return decoder.readUnsignedLong();
    }

    /**
     * Reads a 32-bit floating-point value.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public float readFloat() throws IOException {
        ensureOpen();
        return decoder.readFloat();
    }

    /**
     * Reads a 64-bit floating-point value.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public double readDouble() throws IOException {
        ensureOpen();
        return decoder.readDouble();
    }

    /**
     * Reads a boolean; zero is false and any nonzero byte is true.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public boolean readBoolean() throws IOException {
        ensureOpen();
        return decoder.readBoolean();
    }

    /**
     * Reads an {@code S} element into a caller-owned byte array. Trailing zero
     * bytes are removed unless {@link NpyReadOptions#preserveStringPadding()}
     * is true. Embedded zero bytes are always preserved.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element cannot be completely read
     */
    public byte[] readBytes() throws IOException {
        ensureOpen();
        return decoder.readBytes();
    }

    /**
     * Reads a {@code U} element as endian-aware UTF-32, rejecting surrogate
     * code points and values above U+10FFFF. Supplementary characters become
     * surrogate pairs. Trailing zero slots are removed and embedded U+0000
     * characters are preserved, regardless of the padding option.
     *
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws IOException if the element is truncated, invalid, or cannot be read
     */
    public String readString() throws IOException {
        ensureOpen();
        return decoder.readString();
    }

    /**
     * Reads an {@code S} element using an explicit charset with malformed and
     * unmappable input reported, never replaced. Byte padding is handled as in
     * {@link #readBytes()}, before decoding; this can leave an incomplete
     * multibyte sequence. Each element uses a fresh charset decoder.
     *
     * @param charset the charset used to decode this element
     * @throws IllegalArgumentException if the dtype is incompatible
     * @throws NullPointerException if charset is null
     * @throws java.util.NoSuchElementException if the payload is exhausted
     * @throws IllegalStateException if closed or a previous read failed
     * @throws java.nio.charset.CharacterCodingException if decoding fails
     * @throws IOException if reading fails or the conservative decoded size
     *         exceeds 16 Mi UTF-16 code units; either failure invalidates the reader
     */
    public String readString(Charset charset) throws IOException {
        ensureOpen();
        return decoder.readString(charset);
    }

    /**
     * Closes this reader without draining the payload. Only a stream opened by
     * the path overload is closed. Repeated calls do nothing, even if closing
     * the owned stream previously failed.
     * A close failure identical to an already propagated read failure is not
     * thrown again, preventing try-with-resources self-suppression.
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
                    if (exception != decoder.failure()) {
                        throw exception;
                    }
                }
            }
        }
    }

    private void ensureOpen() {
        if (closed) {
            throw new IllegalStateException("NPY reader is closed", decoder.failure());
        }
    }
}
