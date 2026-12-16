# Architecture

## Goals and scope

Provide a Java 21 API for reading NumPy `.npy` arrays from non-seekable streams without additional runtime dependencies. The design supports:

- Sequential streaming in physical file order.
- Eager arrays with logical multidimensional indexing.
- Numeric, boolean, and fixed-width string dtypes.
- Explicit resource ownership and bounded streaming memory.
- Compatibility with the existing `NpyFormat`, `NpyHeader`, and `NpyVersion` APIs.
- Structured numeric and fixed-width string dtype inspection at any rank,
  including fixed-size subarray fields; rank-one record streaming
  and eager native-width numeric,
  flat S and validated U field columns with immutable snapshots and serialized padding.

Python pickle deserialization is out of scope.

## Release scope and design history

The initial planned public release is 0.1.0. NPY 1.0, 2.0 and 3.0 are implemented,
with ASCII v1/v2 and UTF-8 v3 headers capped at 1 MiB. The
[README support matrix](../README.md#supported-formats-and-limitations) summarizes
current dtype and layout restrictions, and its
[versioning policy](../README.md#versioning) describes pre-1.0 compatibility.
Eager allocation is unlimited by default; finite budgets are opt-in as described
below. All APIs leave buffering explicit and caller-owned streams open.

The staged sections below retain the implementation history. References to a
stage's exclusions or temporary gates describe that stage, not missing features
when later sections explicitly document their implementation.

## Public API overview

The scalar numeric/boolean and fixed-width string eager and streaming APIs below
are implemented. Scalar eager S/U support preserves the streaming contracts.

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

`NpyReadOptions` is an immutable record:

```java
public record NpyReadOptions(boolean preserveStringPadding, long maxEagerAllocationBytes) {
    // Validated canonical constructor, legacy boolean constructor, DEFAULT and builder.
}
```

The existing `NpyReadOptions(boolean)` constructor selects an unlimited budget.
`DEFAULT` and `preserveStringPadding()` remain available. The builder starts
with padding stripped and `maxEagerAllocationBytes == Long.MAX_VALUE`, with
fluent `preserveStringPadding(boolean)`, `maxEagerAllocationBytes(long)` and
`build()` methods. Each build produces an immutable value independent of later
builder changes.

### Configurable eager budgets: Issue #25

Scalar eager `read(...)` and structured eager `readStructured(...)` use an
inclusive, nonnegative `maxEagerAllocationBytes`. Negative values are rejected by both the canonical
constructor and builder setter. Zero is a literal zero-byte allowance, while
`Long.MAX_VALUE` means unlimited. The same options can be reused: a finite limit
applies independently to each eager read. It does not constrain subsequent
exports/conversions or streaming `open(...)`/`openStructured(...)`.

Unlimited eager loading does not calculate or enforce an aggregate
allocation estimate, so aggregate-estimate overflow alone cannot reject it.
Finite mode retains the conservative formulas below with checked aggregate
arithmetic; estimate overflow and budget excess raise explanatory `IOException`
before backing/stride allocation or payload consumption.

Both modes independently validate count/rank, checked shape and serialized
payload arithmetic, Java backing-array capacities (including the flat S byte
product), encoded string width and decoded Unicode size. Empty arrays skip
unused per-element arithmetic and workspace. Unlimited loading can exhaust the
heap; finite estimates are not heap guarantees either. Recommend explicit budgets
for untrusted input, and do not recover from `OutOfMemoryError`.

Structured preflight obtains the immutable options from its reader. Independent
rank/count, serialized payload, field width, Unicode decoded-size and flat S
backing-capacity validation runs in both modes. Only finite mode enters the
checked conservative aggregate estimator. One budget covers all columns and
shared decoder workspace, preserving both the numeric-only and mixed formulas
below. A valid payload whose conservative aggregate estimate overflows `long`
is not rejected in unlimited mode solely for that estimate.
Field projections use the parent's collective preflight, not
independent scalar budgets.

The legacy constructor, accessor and `DEFAULT` retain their binary signatures.
The record remains a `Record`; equality includes both components. The additional
component changes reflection, generated `toString()`/hash values and source
record-pattern arity. One-component patterns require source updates on
recompilation. A test compiles a caller against the original one-component
record and links the resulting bytecode to the current implementation.

The no-options scalar and structured `NpyReader` factories use
`NpyReadOptions.DEFAULT`. Options-aware overloads accept `NpyReadOptions` for
both `InputStream` and `Path` variants. Options remain fixed for the reader's
lifetime; `readBytes()` takes no padding-related boolean parameter.

### Stage 1 eager contract (approved)

`NpyReader.read(InputStream/Path)` and options-aware overloads return an immutable,
thread-safe `NpyArray`. Stage 1 introduced numeric and boolean dtypes; Stage 2
extends the same array to `S` and `U` as specified below. Structured arrays use
the separate APIs described later in this document. Views, reshaping, bulk
streaming reads and public raw-bit scalar streaming access remain out of scope.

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
C order. No backing array or stride array escapes. Scalar eager integers use `long[]`,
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

Scalar eager preflight checks precede backing/stride allocation and payload reads.
A configured finite scalar budget counts primitive backing content plus `rank * 8` stride bytes:
eight bytes per integer (even int8), four per float32, eight per float64, one
per boolean. Existing parsed metadata, JVM object/array overhead and
caller-requested exports are excluded. Checked counts must also fit a Java
array length. Budget or capacity failures raise explanatory `IOException`;
`OutOfMemoryError` is not recovered from. The default has no aggregate budget.
Boundary tests exercise preflight without maximum-sized allocations.

Nonempty strides are products of preceding dimensions for Fortran order and
following dimensions for C order. The physical offset is the sum of each
coordinate times its stride. Checked shape products and Java backing-storage
capacity ensure all valid offsets fit. Empty arrays use unused zero strides,
avoiding overflow for huge dimensions alongside a zero dimension.

Scalar eager reads use `NpyValueDecoder` without a second binary decoder. Neither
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

Finite-budget string preflight includes eight bytes per stride, plus these conservative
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
| `NpyReadOptions` | Immutable read configuration: fixed-width `S` padding and an optional aggregate eager allocation budget. |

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

The reader and eager array expose `NpyVersion` separately. Shared internal header
parsing reads the version once. Existing public signatures and behavior of
`NpyFormat.readVersion`, `NpyFormat.readHeader`, `NpyHeader`, and `NpyVersion`
remain unchanged.

Structured dtype descriptors remain rejected by `NpyFormat.readHeader` and the
scalar reader. The additive structured metadata API below does not change those
contracts.

## Structured arrays: Issue #19

### Stage 1: metadata and safe header parsing (implemented)

The public entry point is:

```java
public static NpyStructuredHeader readStructuredHeader(InputStream input)
        throws IOException;
```

It reads the version prefix and complete bounded header, leaves the input exactly
at the payload, and never closes the stream. It shares header-byte reading,
encodings, quoted-string escape parsing, dictionary validation, shape parsing and
Fortran-order parsing with the scalar header API. Single-byte exact reads preserve
the identity of original `IOException`s, including transient failures on streams
that override only `read()`. There is no buffering, seeking, mark/reset or payload
read. Truncated headers raise `EOFException`; malformed/unsupported headers raise
explanatory `IOException`s. The 1 MiB header cap and existing ASCII v1/v2 and
UTF-8 v3 behavior remain unchanged.

New metadata types are immutable, with package-private header/dtype construction:

| Type | Public accessors |
| --- | --- |
| `NpyStructuredHeader` | `descr()`, `dtype()`, `fortranOrder()`, `shape()` |
| `NpyStructuredDType` | `descriptor()`, `fields()`, `field(String)`, `itemWidthBytes()` |
| `NpyStructuredField` | Public record `(String name, NpyDType dtype, long offsetBytes, List<Long> subarrayShape)`; `isSubarray()`, `itemWidthBytes()` |

`fields()` is an immutable list of actual named fields in declaration order.
The lookup uses exact decoded names, without trimming, case folding or Unicode
normalization. A missing field raises `IllegalArgumentException`; a null name
raises `NullPointerException`. Public field construction rejects empty names,
types other than numeric/`S`/`U` and negative/overflowing byte ranges. Layout construction also
rejects duplicates, overlaps, out-of-order fields and fields beyond record size.

Structured field-name parsing explicitly rejects Python surrogate-valued Unicode
code points U+D800 through U+DFFF with an explanatory `IOException`, before
appending them to Java UTF-16 storage. Otherwise two Python surrogate-valued code
points could become indistinguishable from one supplementary character in the
public Java `String` representation. Ordinary supplementary characters remain
supported, both literal and escaped, without normalization. Validation applies
only to structured field names; existing scalar-header string behavior is
unchanged.

`descr()` and `descriptor()` preserve the original expression from its opening
`[` through its closing `]`, including escapes, internal whitespace and padding
entries. Each field reuses an existing scalar `NpyDType`, preserving the decoded
scalar descriptor spelling and declared byte order. No structured/void kind is
added to `NpyDType`, and `NpyHeader` keeps its existing components and scalar
descriptor semantics.

The original grammar accepted lists of two-item field tuples:

```text
[('xp', '<f8'), ('fp', '<f8')]
[('tag', '|u1'), ('', '|V7'), ('value', '>f8'), ('', '|V8')]
```

Trailing commas are accepted in lists and field tuples. Named fields support
`i1/i2/i4/i8`, `u1/u2/u4/u8`, `f4/f8`, `S` and `U`, under the existing scalar dtype
rules. String metadata support was added in Issue #21 Stage 1, described below.
Unnamed entries must be `|Vn` padding, with nonnegative ASCII-digit widths;
zero widths and leading zeroes are allowed. Padding is not exposed as a field.
Cumulative offsets and total record size are checked `long` values. At least one
named supported field is required.

NumPy serializes supported offsets-dictionary and `align=True` layouts as
descriptor lists with unnamed void padding, including trailing padding. We
preserve that layout without inferring an alignment flag or native ABI rules.
The standard descriptor list cannot express overlapping or out-of-order fields;
nonstandard explicit-offset dictionaries are rejected, and the internal layout
validator independently rejects those layouts.

Nested structures, titles/aliases,
arbitrary dtype-constructor tuples/dictionaries, named void fields, booleans,
objects/pickle, complex and datetime/timedelta fields are
explicitly unsupported. Issue #30 below extends the grammar with subarray shapes
for supported scalar field dtypes. Parsing does not evaluate Python or recursively interpret
arbitrary literals. Existing scalar header grammar and dtype validation placement
are unchanged: scalar headers still accept descriptor strings independently of
whether a scalar value reader supports them.

Metadata may describe any rank, scalar shapes, empty arrays or shape products
larger than `long`. As with the scalar header API, element count, payload-size
products and eager allocation limits are not validated by metadata inspection.
Record layout arithmetic is always validated, even for empty arrays. Stage 1
introduced metadata only; structured payload decoding was added in later stages.

Tests use checked-in fixtures generated by NumPy 2.3.3 and Java-built malformed
inputs. Fixtures include the synthetic `(2001,)` calibration layout, mixed numeric
widths/orders, `align=True`, offsets-dictionary padding, escaped/v3 Unicode names,
empty arrays and NPY v1/v2/v3 headers. Java tests cover exact boundaries, transient
I/O identity, header caps, truncation, invalid layouts and external-package usage.
Maven never invokes Python or NumPy.

### Stage 2: shared numeric decoding primitives (implemented)

Package-private `NpyNumericDecoder` provides stateless exact reads, byte-order
resolution, endian-aware bit assembly, signed interpretation, unsigned widening,
float bit conversion and exact uint64-to-`BigInteger` conversion. Width and byte
order are supplied per operation, so the structured decoder can reuse the
same scratch array for fields with different scalar dtypes and byte orders.
Widths below eight bytes produce zero-extended assembled bits; eight-byte values
retain their raw bit pattern. Unsigned widening to `long` supports only widths
one, two and four; uint64 uses raw bits or the exact `BigInteger` conversion.

The helpers never own or close streams, allocate scratch buffers, count elements
or retain failure state. Exact reads use single-byte input operations, consume
only the requested destination range, and propagate the original `IOException`
without retrying or wrapping. Truncation diagnostics retain the whole element
width and prior byte offset, including when reading string elements in chunks.

`NpyValueDecoder` immediately uses these operations for its numeric and boolean
reads and shares exact reads and bit assembly with its existing string path.
Scalar dtype compatibility checks, remaining-element counts, string validation,
and permanent failure recording remain in `NpyValueDecoder`. `NpyArray` reuses
the uint64 conversion for exact indexed access. No public API, scalar storage,
allocation policy, stream ownership or reader lifecycle changes.

Focused Java tests compare bit assembly with `ByteBuffer`, exercise mixed field
widths/orders on one stream, numeric boundaries and floating-point raw bits, and
check exact read ranges, truncation and transient I/O identity. Streams overriding
only `read()` verify that failures cannot be suppressed by inherited bulk reads;
decoder integration tests verify permanent failure without further stream reads.

### Stage 3: structured streaming and record snapshots (implemented)

This numeric implementation is extended for string fields in Issue #21 Stage 2 below.

The additive public factories are:

```java
public static NpyStructuredReader openStructured(InputStream input) throws IOException;
public static NpyStructuredReader openStructured(InputStream input, NpyReadOptions options) throws IOException;
public static NpyStructuredReader openStructured(Path path) throws IOException;
public static NpyStructuredReader openStructured(Path path, NpyReadOptions options) throws IOException;
```

They are declared on `NpyReader`; existing scalar factories remain unchanged.
Options have no effect on numeric fields; Issue #21 Stage 2 below adds S padding handling.
Initialization parses the version once and shares the structured header parser,
then requires rank one and checks `count * recordWidth` for `long` overflow,
before payload consumption. Empty rank-one arrays are supported, including
layouts with very wide padding. Metadata-only parsing still accepts arbitrary
ranks without validating payload size.

`NpyStructuredReader` exposes `version()`, `header()`, `dtype()`, immutable
`shape()`, `rank()`, `elementCount()`, `fortranOrder()`, `hasNext()`,
`readRecord()` and `close()`. The declared count remains available after reading;
the private remaining count advances only after a complete successful record.
Rank-one physical order is the same under either declared storage order.

On its first record read, the reader allocates an eight-byte scratch array and
one reusable `long[]` with one raw numeric bit slot per field. Empty arrays
allocate no record workspace. For each record it consumes padding to each
field offset, reads that field exactly, and assembles its bits through
`NpyNumericDecoder` using the field's own width and byte order. Trailing padding
is consumed before publishing a record. Padding reads use the same scratch array,
not seeking, skipping or record-width allocations, and accept arbitrary byte
values. Truncation diagnostics report the complete record width and byte offset.
No independent stateful scalar decoder is created for a field.

`NpyRecord` clones completed slots once into private backing storage. No mutable
backing is exposed or shared with the reader, and no partial record escapes on
failure. Retained snapshots remain valid after subsequent reads, failure and
close. Each snapshot shares immutable dtype metadata; a package-private field
index lookup reuses the dtype's exact name map instead of allocating a name map
per snapshot. Integer interpretation, unsigned widening, float conversions and
exact uint64 access reuse `NpyNumericDecoder` without stream I/O.

Numeric record getters are `getLong(String)`, `getUnsignedLong(String)`,
`getUnsignedLongBits(String)`, `getFloat(String)` and `getDouble(String)`.
Compatibility matches scalar typed reads exactly: `getLong` accepts signed
integers and unsigned widths below eight, the uint64 getters require u8, and
float/double getters require f4/f8 respectively. Unknown or incompatible fields
raise `IllegalArgumentException`; null names raise `NullPointerException`.
There is no name normalization or implicit floating-point conversion.

The structured reader owns its count, lifecycle and original `IOException`
failure independently of `NpyValueDecoder`. A failure permanently invalidates it,
with no retry or further reads. Failed/closed state precedes exhaustion;
compatible reads after exhaustion raise `NoSuchElementException`. Metadata stays
available. Caller streams never close, path streams close on initialization
failure or explicit close, and early close never drains. Construction cleanup
uses the existing identity-safe suppression helper. Explicit close propagates
distinct failures; if the same exception instance was already propagated by
`readRecord()`, it is not rethrown from close, preventing try-with-resources
self-suppression. Close remains idempotent even when it fails.

For numeric-only layouts, memory is proportional to field count, not record width or total record count:
eight bytes of primitive scratch, eight bytes per field of reusable staging,
and eight bytes per field for each retained snapshot, excluding object overhead.
No eager columns or new allocation budget are introduced.

Streaming tests use all 2,001 synthetic calibration records in NPY v1/v2/v3,
NumPy-generated signed/unsigned and floating-point bit patterns under uniform and
mixed byte orders, and nonzero aligned/explicit padding. Java-built streams
exercise every byte of a padded record for truncation and transient I/O failure,
snapshot independence, invalid ranks, payload overflow, very wide padding,
concatenation, ownership, cleanup identity and external-package consumption.
Separate scalar Unicode regressions cover truncation and transient failure at
byte 8193 of an 8200-byte `<U2050` element.

### Stage 4: eager structured arrays and field projections (implemented)

`NpyReader.readStructured` has the same four `Path`/`InputStream`, with/without
`NpyReadOptions` overloads as structured opening and returns `NpyStructuredArray`.
It accepts rank-one numeric structures, extended to S/U by Issue #21 Stage 3 below,
including empty arrays. All existing
scalar eager factories, integer storage and allocation accounting are unchanged.

The immutable parent exposes `version()`, the original structured `header()`,
`dtype()`, immutable `shape()`, `rank()`, `elementCount()`, `fortranOrder()`,
`field(String)` and `getRecord(long...)`. A field lookup uses the dtype's exact
name index and returns the same previously constructed immutable `NpyArray`
without copying or lazy mutation. Null and unknown names raise
`NullPointerException` and `IllegalArgumentException`, respectively.

Each column's `NpyHeader` is explicitly **derived scalar metadata**, not the
original structured header: descriptor/dtype come from the selected scalar
field, and version, shape and storage-order flag match the parent. There is one
shared immutable stride array for the parent and all projections. Coordinate
validation reuses `NpyArray`'s null, rank and axis-bounds checks. `getRecord` reads
raw bits from columns and creates an independent immutable snapshot only when
requested; it performs no stream I/O.

The Stage 3 record loop is shared through package-private `readRecordBits()`.
It returns completed reusable raw-bit workspace, valid until the next read.
Streaming copies it into an immutable snapshot; eager loading scatters it
directly into final primitive columns. Neither numeric decoding nor padding
handling is duplicated, and eager loading never allocates an `NpyRecord` per
element. The reader still owns counting and permanent failure state, with no
workspace allocated before the first actual record read.

Native column representations are:

| Field dtype | Private backing |
| --- | --- |
| i1/u1 | `byte[]` |
| i2/u2 | `short[]` |
| i4/u4 | `int[]` |
| i8/u8 | `long[]` |
| f4 | `float[]` |
| f8 | `double[]` |

`NpyArray.fromOwnedColumn` takes exclusive ownership of collectively preflighted completed
columns and immutable shared strides, with no cloning. No mutable aliases leave
the loading code. Native integer access widens raw bits with the shared signed
or unsigned operations; existing scalar `long[]` reads and exports retain their
original direct-access/clone path. Raw/exact uint64 behavior is unchanged.
Exports always allocate defensive copies, widening small native integer columns
into the existing public `long[]` export representation.

Eager preflight always validates rank, count, serialized payload arithmetic and
Java array capacity before allocating columns or consuming payload. A configured
finite aggregate budget additionally counts:

```text
count * sum(native field widths) + 8 * rank
+ (count == 0 ? 0 : 8 * fieldCount + 8)
```

The last term reserves reusable primitive record slots and byte scratch.
Empty arrays allocate neither. Strides are counted once. Padding contributes
to checked serialized payload length, not column content. Parsed/derived metadata,
JVM object/array overhead and requested exports/snapshots remain excluded.
The default is unlimited and skips aggregate estimation. Neither mode guarantees
available heap; `OutOfMemoryError` is not recovered from.
No independent per-column budget checks replace the aggregate check.

`readStructured(InputStream, ...)` closes only its non-owning reader, never the
input. The path overload reuses existing explicit identity-safe cleanup: close
on every eager exit, preserve the original failure, suppress only distinct close
failures, and never self-suppress. Reads stop at the declared payload boundary
or the first failure; no partial array is published, drained or returned.

Tests reuse the NumPy-generated calibration, mixed-width/endian, floating-point
bit-pattern and nonzero-padding fixtures. Reflection-based internal tests check
the actual native backing types, ownership transfer, shared strides and absent
empty workspace without exposing production storage accessors. Budget boundary
tests call preflight without allocating maximum-sized arrays. Additional tests
cover per-byte truncation/transient failure, cleanup identity, concatenation,
defensive exports, metadata provenance, coordinates and external-package usage.

### Structured implementation stages

1. Stage 1 (implemented): structured metadata and safe header parsing.
2. Stage 2 (implemented): shared numeric decoding primitives, preserving scalar behavior.
3. Stage 3 (implemented): `NpyStructuredReader`, explicit `NpyReader.openStructured` factories
   and immutable `NpyRecord` snapshots.
4. Stage 4 (implemented): `NpyStructuredArray`, explicit `NpyReader.readStructured` factories,
   native-width eager columns and immutable `NpyArray` field projections.

All four stages are implemented. Structured
value APIs accept rank one only; metadata inspection is not rank-restricted.
Issue #21 below extends eager fields to S/U. Structured booleans and nested
structures remain unsupported; Issue #30 adds subarray metadata and streaming.

## Structured strings: Issue #21

### Stage 1: metadata and header parsing (implemented)

Structured metadata accepts named scalar `S` and `U` fields alongside numeric
fields. The parser reuses `NpyDType.parse` without changing scalar grammar,
width validation, descriptor spelling or byte-order semantics. `Sn` occupies
`n` bytes; `Un` occupies `4 * n` bytes with checked arithmetic. For example:

```text
[('city', '<U20'), ('population', '<i4'), ('country', '|S2')]
```

has offsets 0, 80 and 84 and record width 86. Both endian orders for `U` are
accepted, as are native/omitted markers. The independent marker is valid only
for zero-width `U`. Metadata parsing imposes no value-decoder string allocation
limits and still accepts arbitrary shape ranks without computing payload size.

`NpyStructuredField` now accepts numeric, `BYTE_STRING` and `UNICODE` kinds.
Named `S0` and `U0` fields retain their identity and declaration order but advance
the offset by zero. Multiple zero-width fields may share an offset with the next
field. Entirely zero-byte records containing named zero-width string fields are
valid: record size is nonnegative, rather than strictly positive. Empty field
lists, padding-only records, duplicate names, overlapping/out-of-order fields,
out-of-bounds ranges and overflowing layouts remain invalid.

Unnamed `|Vn` padding and exact original descriptor expressions are preserved.
There is no inferred native alignment. Field-name lookup and Python
surrogate-valued code-point restrictions are unchanged. Nested structures,
titles/aliases, objects/pickle, booleans and other unsupported kinds remain
rejected. Scalar header parsing continues to reject structured descriptor
lists and to parse scalar descriptor strings independently of dtype validation.
`NpyReadOptions` is unchanged.

Stage 1 initially rejected every string layout in shared reader initialization.
Stage 2 replaced this temporary gate with streaming support and a dedicated
eager-only gate; Stage 3 removed that final gate. Caller/path ownership and identity-safe failure
cleanup remain unchanged.

Ten new checked-in NumPy 2.3.3 fixtures cover mixed numeric/string metadata,
both Unicode endian orders, zero-width fields and zero-byte records, empty arrays
and explicit offsets/nonzero padding, with mixed/empty/zero cases in NPY v1/v2/v3.
JUnit tests additionally cover scalar parsing regressions, malformed and
unsupported descriptors, exact name identity, header boundaries, original
transient I/O failures and the then-required eager structured string rejection paths.
Maven never invokes Python or NumPy.

### Stage 2: shared strings and structured streaming (implemented)

`NpyStringDecoder` is a stateless package-private helper shared by scalar and
structured readers and scalar eager string access. It owns per-element width
validation, trailing S byte padding, fresh strict charset decoder creation,
conservative UTF-16 size validation and endian-aware UTF-32/UCS-4 decoding.
Unicode chunks stay within one field, validate every scalar value, preserve
embedded NUL/BOM/noncharacters and always remove trailing zero slots.
Exact byte reads reuse `NpyNumericDecoder` single-byte operations, never inherited
bulk reads that can conceal a transient `IOException` after partial progress.
No stateful `NpyValueDecoder` is created for a structured field.

The only new public methods are:

```java
public byte[] getBytes(String fieldName);
public String getString(String fieldName);
public String getString(String fieldName, Charset charset) throws IOException;
```

They are declared on `NpyRecord`. Raw/charset access requires S; no-charset string
access requires U. Name lookup and dtype checks precede charset checks. S getters
honor the reader's immutable padding option, then optionally decode with REPORT
for malformed/unmappable input, including final flush. Each charset conversion
uses a fresh decoder and an element-limited read-only buffer; neither conversion
failure nor a hostile decoder can change a snapshot or reader state. U is decoded
and validated before record publication, never lazily in a getter.
Existing numeric accessors, scalar public APIs and read-option contracts are unchanged.

Structured initialization validates rank and checked `count * recordWidth`, using
a zero-width guard rather than division by zero. Nonempty fields share the scalar
16 MiB serialized element limit; empty arrays accept wider supported descriptors
without allocating value storage. The existing 16 Mi UTF-16 code-unit conversion
limit is also shared. Record exhaustion is always shape-driven: S0/U0 and entire
zero-byte records consume no stream bytes or EOF probes, including when multiple
fields share the next positive-width field's offset.

The numeric-only path retains the eight-byte scratch array and one reusable
`long[]`; it allocates no string containers. On the first record request, layouts
with S additionally allocate a field-indexed `byte[][]` with reusable full-width
buffers created as each S field is reached. Layouts with U allocate a field-indexed
`String[]`; UCS-4 decoding uses at most 8192 chunk bytes per active field. Empty
arrays allocate none of this workspace. Padding still uses eight scratch bytes,
not allocations proportional to record width.

After all fields and trailing padding succeed, the reader advances its count and
constructs the snapshot: numeric slots and U reference containers are cloned,
and S buffers are deep-copied. Strings themselves are immutable. Subsequent reads,
partial failures and close cannot mutate completed records; S exports always
copy. Retained decoding memory is proportional to field count and current string
widths, not array length or serialized padding. Caller-retained snapshots consume
additional memory. No new streaming aggregate allocation budget is introduced.

`NpyStructuredReader` retains its independent lifecycle, count and original
failure. I/O and invalid-U failures permanently invalidate it before publication;
later reads/hasNext do no I/O. Charset getter failures do not invalidate anything.
Caller streams remain open, path streams close safely, and identity-safe cleanup,
metadata access after failure/close and no buffering/read-ahead/draining are unchanged.

Stage 2 temporarily rejected S/U fields in eager preflight, including empty arrays
and zero-byte layouts. Stage 3 replaces that gate with the aggregate string-aware
preflight and storage below. Nonempty over-wide fields or payload overflow may
already be rejected during reader initialization.

Two additional NumPy 2.3.3 value fixtures cover raw/non-UTF-8 S bytes, embedded
NUL, padding, Czech/supplementary text, both U byte orders and consecutive
zero-width fields before a numeric field. New structured U0 fixture descriptors
are explicitly little-endian for reproducible bytes on any generator host;
synthetic headers preserve native-order parsing and decoding coverage.
JUnit tests exercise these and Stage 1 fixtures, per-byte string/padding truncation
and transient failures, second-chunk Unicode failures, invalid scalar values,
strict/stateful/hostile charsets, snapshots, exact concatenated-file boundaries,
zero-byte counts through Long.MAX_VALUE, extreme padding, ownership/cleanup and
external-package API consumption. Maven requires neither Python nor NumPy.

### Stage 3: eager structured strings (implemented)

`NpyStructuredArray` accepts mixed numeric/S/U fields using the existing
`NpyReader.readStructured` factories and `NpyArray` accessors/exports. No public
method or read option is added. Numeric columns remain native-width primitive
arrays; S columns use full-width private flat `byte[]`, and U columns use private
`String[]` of validated immutable values. Physical record order is preserved.

The loader calls the same `NpyStructuredReader.readRecordBits()` loop as streaming.
Only after all fields and padding succeed does it scatter numeric bits, copy
current S buffers into final flat columns and retain current immutable U values.
Package-private reader bridges copy bytes without exposing reusable mutable
storage and return immutable Unicode strings; there is no second string decoder,
per-field stateful scalar decoder or per-record `NpyRecord` allocation.

`NpyArray.fromOwnedColumn` adopts collectively preflighted completed columns,
the shared stride array and immutable read options without whole-column copies.
Each exact-name lookup returns the same cached projection with derived scalar
metadata. S exports are deep defensive copies, U exports copy the reference
array, and no mutable backing escapes. `getRecord` copies selected S values,
retains immutable U values and uses numeric bits to construct an independent
immutable snapshot. Record charset conversion checks the original declared width,
even when the snapshot already contains padding-trimmed S bytes.

The configured padding policy applies equally to projections and records.
S has no implicit charset; a fresh strict decoder receives bounded read-only
input, and malformed conversion affects only that getter. U decoding validates
scalar values eagerly, preserves embedded NUL and always removes trailing zero
slots. The 16 MiB encoded-element and 16 Mi UTF-16 conversion limits are unchanged.
S0/U0 and entire zero-byte records are shape-counted without reading or probing
input. Empty arrays allocate no record workspace, including huge valid descriptors.
Value support remains rank-one; all existing unsupported field kinds remain rejected.

#### Exact conservative aggregate preflight

Define `N` as record count, `F` as total named field count, `r` as rank (one),
`s`/`u` as counts of S/U fields, `S` as the sum of S encoded widths, and `W` as
the largest U encoded width (zero when absent). For a finite eager budget, before
payload reads or column allocation, checked arithmetic enforces this single total
at or below `NpyReadOptions.maxEagerAllocationBytes()`:

```text
D = sum(numeric native widths) + S + sum_U(encodedWidth + 104)

8*r + 64*(s+u) + N*D
+ (N == 0 ? 0 :
    8*F + 8
    + (s == 0 ? 0 : 8*F + S)
    + (u == 0 ? 0 : 8*F + 4*W + 16*1024 + 256))
```

The `104` is an eight-byte U reference plus 96 bytes of conservative object/backing
overhead; encoded width bounds worst-case UTF-16 content. Each string column's
64-byte reserve covers array/staging overhead. Nonempty workspace includes one
numeric bit slot per named field plus eight scratch bytes, field-indexed S/U
references, all reusable S buffers, and one peak Unicode workspace. Unicode fields
decode sequentially, so their workspaces use the maximum, not the sum; staged
immutable strings are reused in columns, not copied. The Unicode reserve retains
the scalar formula for bounded chunk storage and conservative builder
growth/inflation/copying. Numeric-only accounting reduces exactly to Issue #19's
formula above; scalar eager accounting is unchanged.

For `N == 0`, `N*D` is zero without computing per-element widths/content/workspace;
only shared strides and 64 bytes per string field are reserved. Zero-width S-only
records have zero per-record content cost, without division by zero. Every column
length must fit a Java array, including each flat S product `N * encodedWidth`.
Serialized payload products are always checked. Independent rank/count, field
layout/padding, per-element string width, Unicode decoded-size and backing-array
capacity checks also run when unlimited. Aggregate additions/multiplications run
only in finite mode; unlimited mode skips the estimate entirely, so aggregate
overflow alone cannot reject an otherwise valid load. Arithmetic/capacity/budget
failures raise explanatory `IOException` before payload consumption. There are
no independent per-field budgets.

Padding contributes to checked serialized length, not retained columns.
Parsed/derived metadata, unreserved JVM object/array overhead and caller-requested
exports, snapshots and charset conversions remain excluded. This conservative
model can reject actual strings that would fit and is not a heap guarantee;
`OutOfMemoryError` is never caught.

Stream ownership, exact boundaries, original I/O identity, permanent reader failure
and identity-safe cleanup are unchanged. No partial array escapes. New v1/v2/v3
NumPy fixtures exercise multiple differently sized S fields, both U byte orders,
Czech/supplementary text, embedded NUL, malformed charset bytes and nonzero
leading/inter-field/trailing padding. Tests also cover backing ownership/caching,
deep exports/snapshots, exact budget and plus-one boundaries, aggregate overflow,
empty enormous descriptors, every record byte's truncation/transient failure,
cleanup suppression and external-package APIs. Preflight boundary tests allocate
no maximum-sized columns. The successful 16 MiB S/U decoding regression runs once,
with supplementary Unicode and generated input rather than a large fixture.
All 41 structured NumPy fixtures have a byte-for-byte reproduction check;
Python/NumPy are not used by Maven.

## Structured subarrays: Issue #30

Stage 1 adds metadata only. A named field can use a three-item tuple such as
`('embedding', '<f4', (128,))`. The existing `dtype()` accessor returns the base
scalar dtype, including its byte-order marker. `subarrayShape()` is an immutable
list of field dimensions, independent of the parent shape. `isSubarray()`
distinguishes scalar fields (empty dimension list) from subarrays, even those
with zero elements. The three-argument scalar constructor and original accessors
are retained. The fourth record component changes record-pattern arity, reflective
record components, and the generated `toString()` and hash values; equality now
includes the shape.

NumPy 2.3.3 writes a numeric field constructed with `()` as a two-item scalar
descriptor. It writes `(1,)`, `(0,)` and `(3, 0)` as three-item descriptors and
canonicalizes a bare integer constructor shape to a singleton tuple. The parser
accepts the serialized tuple forms, not bare integer shapes or an explicit third
item of `()`. Zero-width fields can share the next field's offset. NumPy 2.3.3's
tuple constructor rejected the probed `S0` and `U0` subarrays; Java metadata
supports zero-width bases when explicitly described in a header.

Dimensions are validated individually. Any zero dimension makes the element
count zero before multiplication; otherwise products must fit `long`.
`itemWidthBytes()` is the checked element count times base width (one base
element for scalars). Layout validation and offset accumulation use the full
field width. Unnamed `|Vn` padding stays a two-item entry. The accepted scalar
families, NPY version handling, and Unicode name rules are unchanged; nested
structured dtypes, structured booleans and objects/pickle remain unsupported.

Outside quoted strings, the shared header parser recognizes only ASCII space,
tab, form feed, line feed, and carriage return as structural whitespace.

Stage 2 enables subarray values in `openStructured` and Stage 3 adds
`readStructured` support. Both value readers require rank-one parents.

Streaming initialization checks record payload arithmetic and preflights each
subarray's element count, flat `S` capacity, and applicable string width limit.
Empty parents need no subarray storage; empty fields need no element reads.
The eager allocation budget does not apply to streaming. Capacity checks do
not bound the total heap used by a record or by retained snapshots.

The reader shares read-only C-order strides between projections of a field and
reuses numeric/padding and Unicode decode scratch buffers. Numeric values go
directly into native-width primitive arrays, `S` bytes into a flat array, and
validated `U` elements into a `String[]`. Each record takes ownership of its own
completed projections after all trailing padding has been consumed. Payload
failures retain the same terminal reader state and exception identity as
scalar-field reads. The reader never allocates a record-width padding buffer.

```java
NpyArray embedding = record.field("embedding");
float firstComponent = embedding.getFloat(0);
```

`NpyRecord.field(name)` returns the same immutable projection on repeated access;
its shape is the field shape alone, not the parent shape. It preserves the base
dtype/order and the `S` padding option, and uses `NpyArray`'s defensive exports.
Ordinary scalars use the existing rank-zero `NpyArray` representation and are
projected lazily. Scalar getters retain their original behavior and reject
subarray fields rather than selecting the first element.

Eager field projections append subarray dimensions to the parent shape.
They use C-order strides even for a parent marked Fortran order; scalar
columns keep the parent shape and flag.

```java
NpyStructuredArray profiles = NpyReader.readStructured(Path.of("profiles.npy"));
NpyArray embeddings = profiles.field("embedding"); // (recordCount, 128)
float firstComponent = embeddings.getFloat(0, 0);
```

Eager preflight checks total serialized payload width, expanded element counts,
flat `S` byte lengths, and encoded/decoded string limits before allocating
columns or reading payload. Zero dimensions short-circuit products, and an
empty parent needs no element storage even for a large field shape. Eager
decoding writes subarrays directly into their record's contiguous range in
each native-width column, using the same field decoders as streaming. Scalar
staging and padding handling are unchanged. No per-record objects are created
during loading; an explicit `getRecord` copies only the requested row.

The finite aggregate budget retains all scalar-only charges. For subarrays
it adds the combined-shape strides and a per-field `int` length slot, plus
column storage for `recordCount * fieldElementCount` values. Numeric and `S`
elements are charged at native/encoded width, and `U` at encoded width plus
104 bytes for the reference and object/content overhead beyond that width.
The existing 64-byte reserve per string column still applies. There is no
scalar `S`/`U` staging for subarrays. Peak Unicode workspace uses the largest
element width that requires decoding, plus one reusable 8 KiB chunk if
nonzero-width `U` subarray elements are present. No padding-sized workspace is
allocated. Unlimited mode skips the aggregate estimate, not the capacity checks.

## Dtype compatibility

| NumPy dtype | Java access | Notes |
| --- | --- | --- |
| `int8`, `int16`, `int32`, `int64` | `long` | Exact sign extension. |
| `uint8`, `uint16`, `uint32` | `long` | Exact zero extension. |
| `uint64` | `BigInteger` | Preserves the full unsigned range. |
| `float32` | `float` | Preserve native precision. |
| `float64` | `double` | Preserve native precision. |
| Boolean | `boolean` | Scalar arrays only; zero is false and any nonzero byte is true. |
| Fixed-width byte strings (`S`) | `byte[]` | Raw byte access; trailing NUL padding is stripped by default and preserved when `preserveStringPadding` is `true`. Explicit `Charset` decoding is optional; there is no default encoding. |
| Fixed-width Unicode (`U`) | `String` | Decode endian-aware UCS-4 into Java strings. |
| `T` / `StringDType` | Unsupported | Do not infer a wire format or deserialize pickle. |
| Object (`O`) | Unsupported | Never deserialize Python pickle. |
| Structured dtypes | `NpyRecord` snapshots / `NpyStructuredArray` | Metadata accepts any rank; rank-one streaming and eager loading accept numeric/S/U fields. |
| float16, extended floats, complex, datetime/timedelta, standalone void and other dtypes | Unsupported | Fail explicitly; unnamed void padding is supported only in structured layouts. |

Preserve the original dtype descriptor, including byte-order information. Multi-byte numeric and Unicode values are decoded using their declared byte order. Validate dtype widths and byte-order markers before consuming payload.

## String semantics

The following semantics apply to scalar and structured streaming/eager strings.

For `S`, streaming `readBytes()` strips trailing NUL padding when using the
default `NpyReadOptions`. Set `preserveStringPadding` to `true` in the options
passed to `NpyReader.open(...)` or `NpyReader.read(...)` to preserve the complete fixed-width byte
sequence, including trailing NUL bytes. Embedded NUL bytes are always preserved.
Eager `getBytes` and `getString(Charset, ...)` use the same padding semantics.

The NPY dtype alone cannot distinguish trailing NUL padding from actual trailing
NUL content. Consequently, the default treats trailing NUL bytes as padding;
preserving them requires `preserveStringPadding`. `readString(Charset)` decodes
exactly the byte sequence selected by `readBytes()`, with padding handling
**before** charset decoding. It uses a fresh `CharsetDecoder` per element with
both malformed and unmappable actions set to `REPORT`, including end-of-input
and flushing. Errors propagate as `CharacterCodingException` subclasses.
Scalar streaming conversion failures permanently invalidate the scalar reader;
completed record/array getter failures do not invalidate anything.
There is no implicit charset, cross-element decoder state or character-level trimming.

Byte trimming can invalidate a multibyte encoding: `S2` bytes `41 00` become a
single incomplete byte for UTF-16LE with default options; preserving padding
decodes the complete pair as `"A"`. This is intentional byte-string semantics.

For `U`, expose Java `String` values. Decode four-byte slots explicitly as endian-aware UCS-4, converting supplementary code points to Java surrogate pairs. Preserve embedded zero values and always remove trailing zero slots, independently of `preserveStringPadding`. Reject surrogate-valued slots and values above U+10FFFF with an explanatory `IOException`; even adjacent high/low surrogate slots are invalid UTF-32. Accept Unicode noncharacters, and retain U+FEFF as content without BOM detection. Native byte order is the reading JVM's native order. The `|` marker remains valid only for zero-width Unicode.

`S0` and `U0`, including `|U0`, produce empty values with no payload I/O.
Remaining elements are tracked independently of payload bytes, so a nonempty
shape can contain multiple zero-width values.

String mechanics belong to shared `NpyStringDecoder`; scalar failure accounting
belongs to `NpyValueDecoder`, while structured failure accounting belongs to
`NpyStructuredReader`. Exact reads and bit assembly reuse `NpyNumericDecoder`;
`NpyReader` checks its scalar lifecycle and delegates. Read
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

Scalar and structured reader close operations do not rethrow a close `IOException`
that is the same instance as an already propagated read failure, preventing Java
try-with-resources self-suppression. Distinct close failures propagate (and are
suppressed by try-with-resources when its body also fails); close-only failures
propagate directly. Closing remains idempotent even after a close failure.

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

## Original implementation milestones (completed)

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