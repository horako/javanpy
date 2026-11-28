# Architecture

## Goals and scope

Provide a Java 21 API for reading NumPy `.npy` arrays from non-seekable streams without additional runtime dependencies. The design supports:

- Sequential streaming in physical file order.
- Eager arrays with logical multidimensional indexing.
- Numeric, boolean, and fixed-width string dtypes.
- Explicit resource ownership and bounded streaming memory.
- Compatibility with the existing `NpyFormat`, `NpyHeader`, and `NpyVersion` APIs.

Python pickle deserialization is out of scope.

## Public API sketch

The numeric/boolean and fixed-width string eager APIs and streaming APIs below
are implemented. Stage 2 adds eager `S` and `U` without changing streaming contracts.

The approved fixed-width string accessors on `NpyReader` are:

```java
public byte[] readBytes() throws IOException;                 // S only
public String readString() throws IOException;                // U only
public String readString(Charset charset) throws IOException; // S only
```

There are no implicit charset conversions or raw Unicode-byte accessors.

```java
// The caller owns the InputStream.
NpyArray array = NpyReader.read(input);
NpyArray configured = NpyReader.read(otherInput, new NpyReadOptions(true));
// Padding options affect S values only.

NpyVersion version = array.version();
NpyHeader header = array.header();
NpyDType dtype = array.dtype();

long integer = array.getLong(1, 2);
long[] physicalCopy = array.toLongArray();
```

```java
// The reader owns the stream opened for the Path.
try (NpyReader reader = NpyReader.open(path, new NpyReadOptions(true))) {
    NpyVersion version = reader.version();
    NpyHeader header = reader.header();
    NpyDType dtype = reader.dtype();

    while (reader.hasNext()) {
        byte[] bytes = reader.readBytes(); // S dtype; preserves trailing NUL padding
    }
}
```

`NpyReadOptions` is an immutable configuration object. Its smallest practical public API is:

```java
public record NpyReadOptions(boolean preserveStringPadding) {
    public static final NpyReadOptions DEFAULT = new NpyReadOptions(false);
}
```

The no-options `NpyReader.open(...)` and `NpyReader.read(...)` methods use
`NpyReadOptions.DEFAULT`. Options-aware overloads accept `NpyReadOptions` for
both `InputStream` and `Path` variants. Options remain fixed for the reader's
lifetime; `readBytes()` takes no padding-related boolean parameter.

### Stage 1 eager contract (approved)

`NpyReader.read(InputStream/Path)` and options-aware overloads return an immutable,
thread-safe `NpyArray`. Stage 1 introduced numeric and boolean dtypes; Stage 2
extends the same array to `S` and `U` as specified below. Structured arrays,
views, reshaping, bulk streaming reads and public raw-bit streaming access
remain out of scope.

The public metadata accessors are `version()`, `header()`, `dtype()`,
`shape()` (`List<Long>`, immutable), `rank()` (`int`), `elementCount()` (`long`)
and `fortranOrder()` (`boolean`). Typed accessors accept `long... indices`:

| Dtype | Element accessor | Defensive export |
| --- | --- | --- |
| Signed integers, uint8/16/32 | `getLong` | `toLongArray()` |
| uint64 | `getUnsignedLong` (`BigInteger`), `getUnsignedLongBits` (`long`) | `toUnsignedLongBitsArray()` |
| float32 | `getFloat` | `toFloatArray()` |
| float64 | `getDouble` | `toDoubleArray()` |
| Boolean | `getBoolean` | `toBooleanArray()` |

Exports are independent primitive arrays in **physical file order**, not logical
C order. No backing array or stride array escapes. Integers use `long[]`,
including raw bits for uint64; float32 uses `float[]`, float64 `double[]`, and
booleans `boolean[]`. There is no numeric boxing during loading, including
uint64: an internal decoder raw-bit method is shared with the existing
`readUnsignedLong()` implementation, and exact eager `BigInteger` values are
created only when requested.

Compatibility is checked before coordinates. Incompatible access/exports throw
`IllegalArgumentException`; null indices throw `NullPointerException`, wrong
rank throws `IllegalArgumentException`, and coordinates outside an axis throw
`IndexOutOfBoundsException`. Scalars require zero indices. Empty arrays have no
valid coordinates. These errors cannot mutate the array.

Preflight checks precede backing/stride allocation and payload reads. An internal
256 MiB budget counts primitive backing content plus `rank * 8` stride bytes:
eight bytes per integer (even int8), four per float32, eight per float64, one
per boolean. Existing parsed metadata, JVM object/array overhead and
caller-requested exports are excluded. Checked counts must also fit a Java
array length. Budget or capacity failures raise explanatory `IOException`;
`OutOfMemoryError` is not caught. This is a fixed internal limit, not a new
read option. Boundary tests exercise preflight without maximum-sized allocations.

Nonempty strides are products of preceding dimensions for Fortran order and
following dimensions for C order. The physical offset is the sum of each
coordinate times its stride. Checked shape products and the eager allocation
limit ensure all valid offsets fit. Empty arrays use unused zero strides,
avoiding overflow for huge dimensions alongside a zero dimension.

Eager reads use `NpyValueDecoder` without a second binary decoder. Neither
eager overload introduces buffering or reads past the payload. Caller streams
are never closed; owned path streams close on success or failure, with close
failures suppressed behind primary failures only when they are different
exception instances. Reusing the primary exception during close must not trigger
self-suppression. A close failure after successful reading propagates directly.
Original read failures propagate, and a failed load never returns a partial array.

### Stage 2 eager strings (approved)

| Dtype | Element access | Physical-order export |
| --- | --- | --- |
| `S` | `getBytes(long...)`, `getString(Charset, long...)` | `toBytesArray()` (`byte[][]`, deep copy) |
| `U` | `getString(long...)` | `toStringArray()` (defensive array copy) |

`S` values reside in a private flat `byte[]` containing the complete fixed-width
payload in physical order. An internal `NpyValueDecoder.readBytesInto` fills
each element directly through the existing exact-read implementation, without
temporary element arrays or a second binary decoder. Padding is handled on
access according to the immutable options supplied to `read(...)`, identically
to streaming. Even zero-length byte results are independent arrays.

Explicit charset access creates a fresh strict decoder using the same
configuration and conservative decoded-size check as streaming. The charset
receives a sliced read-only buffer whose capacity is limited to the selected,
padding-adjusted element; it cannot modify or expose private storage.
`getString(Charset, ...)` reports malformed, unmappable, incomplete and flushing
errors as `CharacterCodingException` subclasses. There is no implicit charset.
An accessor conversion failure does not invalidate the immutable array and
performs no I/O. Checks run in order: dtype, charset, indices, decoded-size
limit, conversion.

`U` values reside in a private `String[]`. Loading calls the existing validated
endian-aware UTF-32 `NpyValueDecoder.readString()` for every element; no eager
Unicode decoding is introduced. Java strings are immutable, so the export
clones only the reference array. Both kinds use the existing logical C/Fortran
strides, support scalars and zero-width strings, and retain exact payload
boundaries. Empty arrays can retain arbitrarily wide validated descriptors
without element workspace or value allocation.

String preflight includes eight bytes per stride, plus these conservative
allocation estimates, checked before allocating backing/strides or reading payload:

| Component | Estimated bytes |
| --- | --- |
| Backing-array and decoder scratch overhead | 64, for either string kind |
| Flat `S` data | `count * encodedWidth` |
| `U` reference array | `count * 8` |
| `U` string objects/backing overhead | `count * 96` |
| `U` worst-case UTF-16 content | `count * encodedWidth` |
| Nonempty `U` decoder workspace | `4 * encodedWidth + 16 * 1024 + 256` |

The Unicode workspace reserve covers bounded chunk storage and conservative
builder growth, inflation and copying, while final string content is accounted
for separately. Zero-width `U0` still budgets references and conservative object
estimates. S decoding has no element-sized workspace. Empty arrays have no
element-dependent estimates. These are explicit conservative estimates, not
portable JVM heap-size guarantees; `OutOfMemoryError` is not caught. Headers,
caller-requested exports and on-demand charset conversions are outside the
aggregate eager-load budget. Existing numeric/boolean accounting is unchanged.

The existing 16 MiB encoded-element and 16 Mi UTF-16 decoded-value limits still
apply. Limits are checked before payload reads for nonempty arrays. Checked
capacity arithmetic uses subtraction/division after validating widths, avoiding
overflow for large counts or empty arrays with very large descriptors. Counts
must still fit the initial Java indexing/backing representation (`int` capacity).
Conservative estimates can reject data whose actual decoded values would fit.

### API responsibilities

| API | Responsibility |
| --- | --- |
| `NpyReader.open(InputStream)` | Open a sequential reader without taking ownership of the input. |
| `NpyReader.open(InputStream, NpyReadOptions)` | Open a sequential reader using the supplied options without taking ownership of the input. |
| `NpyReader.open(Path)` | Open an owned stream and return a closeable reader. |
| `NpyReader.open(Path, NpyReadOptions)` | Open an owned stream and return a closeable reader using the supplied options. |
| `NpyReader.read(InputStream)` | Read an eager array without closing the caller’s input. |
| `NpyReader.read(InputStream, NpyReadOptions)` | Read an eager array using the supplied options without closing the caller’s input. |
| `NpyReader.read(Path)` | Read an eager array and close the internally opened stream. |
| `NpyReader.read(Path, NpyReadOptions)` | Read an eager array using the supplied options and close the internally opened stream. |
| `NpyReader` | Expose version, header, dtype, and typed sequential reads. |
| `NpyArray` | Expose version, header, dtype, and typed logical indexing. |
| `NpyDType` | Describe the original descriptor, dtype kind, item width, and byte order. |
| `NpyReadOptions` | Immutable read configuration, including whether fixed-width `S` padding is preserved. |

Typed accessors reject incompatible dtypes rather than silently converting values with possible precision loss. A type mismatch must be detected before consuming the element.

The initial public API does not include bulk reads. The internal decoder should nevertheless permit future bulk reading into caller-provided primitive arrays without a separate decoding implementation. Bulk range and partial-failure semantics can be designed when the feature is justified.

**Alternative:** Java `Stream` and `Iterator` APIs are familiar, but checked I/O failures and ownership are less straightforward. A dedicated reader makes those contracts explicit.

## Internal architecture

A single sequential decoder is the foundation for both usage patterns:

1. Parse the NPY version and header.
2. Parse and validate the scalar dtype descriptor.
3. Validate element count and payload size with checked arithmetic.
4. Decode each element in physical file order.
5. For eager reading, store decoded elements in a private backing representation.

The decoder handles partial reads without seeking or `mark`/`reset`. It must not request or prefetch data beyond the declared payload. Eager and streaming paths must not have separate binary decoding implementations.

### Input streams and buffering

`InputStream` remains the primary input abstraction. javanpy deliberately does
not wrap caller-provided streams in `BufferedInputStream` or otherwise introduce
hidden buffering or read-ahead. This is an architectural decision, not a
missing optimization: callers control whether and how to buffer, including the
buffer size, memory use, and stream composition. `NpyReader.open(Path)` must
not introduce automatic buffering at this stage either.

Sequential decoding must respect the declared NPY payload boundary. A
caller-supplied `BufferedInputStream` can nevertheless prefetch bytes beyond that
boundary into its own buffer. If additional data follows the NPY payload, the
caller must continue reading through the same buffered stream to access it.

Future performance improvements may optimize decoding or use bounded bulk reads,
but must not introduce hidden read-ahead beyond the requested payload.

## Existing API compatibility

The current `NpyHeader` record exposes `descr()`, `fortranOrder()`, and `shape()`. It does not expose the version.

The new reader and eager array should expose `NpyVersion` separately. Internally, header parsing can be factored so the version is read once and the remaining header is parsed through shared code. Existing public signatures and behavior of `NpyFormat.readVersion`, `NpyFormat.readHeader`, `NpyHeader`, and `NpyVersion` remain unchanged.

Structured dtype descriptors are currently rejected by the header parser and remain unsupported in the initial array reader.

## Dtype compatibility

| NumPy dtype | Proposed Java access | Notes |
| --- | --- | --- |
| `int8`, `int16`, `int32`, `int64` | `long` | Exact sign extension. |
| `uint8`, `uint16`, `uint32` | `long` | Exact zero extension. |
| `uint64` | `BigInteger` | Preserves the full unsigned range. |
| `float32` | `float` | Preserve native precision. |
| `float64` | `double` | Preserve native precision. |
| Boolean | `boolean` | Validate representation against NumPy fixtures. |
| Fixed-width byte strings (`S`) | `byte[]` | Raw byte access; trailing NUL padding is stripped by default and preserved when `preserveStringPadding` is `true`. Explicit `Charset` decoding is optional; there is no default encoding. |
| Fixed-width Unicode (`U`) | `String` | Decode endian-aware UCS-4 into Java strings. |
| `T` / `StringDType` | Unsupported initially | Do not infer a wire format or deserialize pickle. |
| Object (`O`) | Unsupported | Never deserialize Python pickle. |
| Structured and other dtypes | Unsupported initially | Fail explicitly. |

Preserve the original dtype descriptor, including byte-order information. Multi-byte numeric and Unicode values are decoded using their declared byte order. Validate dtype widths and byte-order markers before consuming payload.

## String semantics

The following semantics apply to both streaming and eager string access.

For `S`, streaming `readBytes()` strips trailing NUL padding when using the
default `NpyReadOptions`. Set `preserveStringPadding` to `true` in the options
passed to `NpyReader.open(...)` or `NpyReader.read(...)` to preserve the complete fixed-width byte
sequence, including trailing NUL bytes. Embedded NUL bytes are always preserved.
Eager `getBytes` and `getString(Charset, ...)` use the same padding semantics.

The NPY dtype alone cannot distinguish trailing NUL padding from actual trailing NUL content. Consequently, the default treats trailing NUL bytes as padding; preserving them requires `preserveStringPadding`. `readString(Charset)` decodes exactly the byte sequence selected by `readBytes()`, with padding handling **before** charset decoding. It uses a fresh `CharsetDecoder` per element with both malformed and unmappable actions set to `REPORT`, including end-of-input and flushing. Errors propagate as `CharacterCodingException` subclasses and permanently invalidate the reader. There is no implicit charset, cross-element decoder state or character-level trimming.

Byte trimming can invalidate a multibyte encoding: `S2` bytes `41 00` become a
single incomplete byte for UTF-16LE with default options; preserving padding
decodes the complete pair as `"A"`. This is intentional byte-string semantics.

For `U`, expose Java `String` values. Decode four-byte slots explicitly as endian-aware UCS-4, converting supplementary code points to Java surrogate pairs. Preserve embedded zero values and always remove trailing zero slots, independently of `preserveStringPadding`. Reject surrogate-valued slots and values above U+10FFFF with an explanatory `IOException`; even adjacent high/low surrogate slots are invalid UTF-32. Accept Unicode noncharacters, and retain U+FEFF as content without BOM detection. Native byte order is the reading JVM's native order. The `|` marker remains valid only for zero-width Unicode.

`S0` and `U0`, including `|U0`, produce empty values with no payload I/O.
Remaining elements are tracked independently of payload bytes, so a nonempty
shape can contain multiple zero-width values.

All binary string decoding and streaming failure accounting belongs to
`NpyValueDecoder`; `NpyReader` only checks its lifecycle and delegates. Read
options are immutable for the decoder/array lifetime. Streaming string storage
is allocated lazily during reads; eager backing is preflighted and allocated once.
Streaming `S` reads use an element-sized byte array; eager `S` loading writes
directly into private flat backing storage. `U` reads use bounded chunks within
the current element, never a buffer of the entire array or automatic input-stream
buffering. Exact reads use single-byte input operations so the default
`InputStream` bulk-read implementation cannot suppress I/O failures after partial
progress. No read request crosses the current element boundary.

### Variable-width strings and pickle

NumPy’s 2.3.3 NPY writer writes non-legacy dtypes using pickle and represents them as an object dtype in the header. Such files cannot safely be distinguished from ordinary object arrays by the header alone. Reject them without reading or deserializing the pickle payload.

This observation is specific to the investigated NumPy version; future serialization formats require separate evaluation. See also [NumPy’s string dtype documentation](https://numpy.org/doc/stable/user/basics.strings.html).

## Streaming and array order

Streaming always returns elements in physical file order. It does not reorder Fortran-order data.

For a logical array `[[0, 1, 2], [3, 4, 5]]`:

| Storage order | Streamed sequence |
| --- | --- |
| C | `0, 1, 2, 3, 4, 5` |
| Fortran | `0, 3, 1, 4, 2, 5` |

An eager array retains physical order internally and uses strides to map logical indices:

- C-order: the last dimension varies fastest.
- Fortran-order: the first dimension varies fastest.

Logical access therefore returns the same value for the same coordinates regardless of storage order. A scalar shape `()` contains one element; any zero-sized dimension makes the array empty.

**Alternative:** Reorder Fortran arrays into C-order during eager reading. This simplifies one indexing formula but adds work and may require another large allocation.

## Resource ownership and memory

### Ownership

- A caller-provided `InputStream` is never closed by the library, including on failure or when the reader is closed.
- A `Path`-based API owns the stream it opens.
- `read(Path)` closes its stream on success or failure.
- `open(Path)` returns a closeable reader; construction failure closes the newly opened stream.
- Closing a reader early does not drain its input. After early close or failure, the stream may be positioned partway through the payload.

These behaviors require explicit tests for success, failure, and early termination.

### Memory

Streaming uses memory proportional to the header, rank, bounded decoder buffer, and current returned value—not the total element count. Fixed-width string values can themselves be large and require checked allocation limits.

String streaming has internal limits of 16 MiB encoded bytes per element and
16 Mi UTF-16 code units per decoded value. Reject nonempty arrays with wider
string descriptors at open, before reading payload or allocating string storage.
Empty arrays may retain wider descriptors without allocating values. Keep widths
as `long` until validated and use checked payload arithmetic, allowing zero width.

Before charset decoding, conservatively check declared byte width multiplied by
`CharsetDecoder.maxCharsPerByte()` against the decoded limit, before allocating
or reading the element. A rejected expansion raises `IOException` and permanently
invalidates the reader. This may reject a charset whose particular output would
have fitted. Unicode decoding checks its worst-case two UTF-16 units per slot.
Do not catch `OutOfMemoryError`: limits cannot guarantee available heap.
Boundary tests exercise validation without allocating maximum-sized values.

Eager reading uses memory proportional to the payload plus representation overhead. The backing representation stays private so segmented storage can be introduced later.

Public counts and indices should use `long`. Initially, reject eager arrays that exceed supported Java backing-storage or allocation limits with an explanatory error. Check shape products and payload byte counts for overflow before consuming the payload. Handle zero dimensions before multiplication.

## Errors and reader lifecycle

- `hasNext()` checks the declared remaining element count without I/O; it does not establish that the payload is complete.
- Truncated input produces `EOFException`.
- Underlying I/O failures propagate as `IOException`.
- Invalid or unsupported file data produces an explanatory `IOException`.
- Invalid indices and incompatible typed access are caller errors.
- Incompatible typed reads throw `IllegalArgumentException` before exhaustion.
  Null charset arguments on `S` readers throw `NullPointerException`.
  Checks run in order: closed/failed state, dtype, charset argument, exhaustion.
  Caller errors consume no element and do not invalidate the reader.
- Reading past the declared element count produces a documented `NoSuchElementException`.
- After an I/O failure or malformed element, the reader is unusable.
- Subsequent reads and `hasNext()` throw `IllegalStateException` with the original
  I/O, decoding or decoded-allocation-limit failure as cause, including after
  close. Metadata remains available. Closing is idempotent and does not drain.
- No eager array is returned after a partial read failure.

A reader is single-use and not thread-safe.

## Testing strategy

Use checked-in NumPy-generated fixtures so Maven tests do not require Python or NumPy at runtime.

- Numeric and boolean dtypes, endian variants, unsigned boundaries, and floating-point special values.
- `S` zero-width values should return an empty byte sequence in both modes. Verify that default options strip trailing NUL bytes while retaining embedded NUL bytes, and that `preserveStringPadding=true` returns the complete fixed-width sequence. Cover both behaviors for eager `getBytes()` and streaming `readBytes()`, and confirm options do not change during an array or reader's lifetime. Also cover non-UTF-8 bytes. `U` values with both byte orders, supplementary characters, and malformed values.
- Asymmetric C- and Fortran-order arrays, scalars, empty arrays, 1D arrays, and higher-rank arrays.
- Streaming physical sequences compared with eager logical coordinates.
- Non-seekable streams, short reads, truncation, injected I/O failures, and exact payload boundaries.
- Caller-owned and `Path` ownership on success, failure, and early close.
- Overflow, large counts, and eager allocation limits.
- Object and `StringDType` fixture rejection without pickle deserialization.

## Implementation milestones

1. Finalize API names, typed access, errors, and allocation limits.
2. Share version/header parsing internally and introduce the bounded sequential decoder.
3. Add numeric and boolean streaming and eager access, including C/Fortran indexing.
4. Add fixed-width `S` and `U` access, including explicit charset decoding.
5. Complete compatibility, resource-ownership, overflow, and failure coverage, then update user documentation.

Each feature and bug fix includes appropriate tests. Run `mvn test` after code changes.

## Decisions requiring approval

Stage 1 names, exception types, uint64 exact/raw-bit access, metadata placement,
defensive physical-order exports and allocation accounting are approved as
specified above. Remaining decisions concern future work only:

- Stage 2 eager string accessor/export names and allocation estimates are approved
  and implemented above; further dtype or bulk API extensions need separate approval.
- Raw Unicode code-point access, if justified later. Strict scalar decoding,
  zero-width string support and the string allocation limits above are approved
  for streaming in Issue #14.