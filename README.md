# javanpy

Read NumPy `.npy` arrays in Java 21 or later, without runtime dependencies or
Python at runtime.

The library reads and validates NPY metadata headers and scalar dtype descriptors,
and streams numeric, boolean and fixed-width string values in physical file order.
Numeric, boolean, and fixed-width string arrays can also be loaded eagerly for
multidimensional access. Structured numeric and fixed-width `S`/`U` dtype headers
can be inspected without reading their payload, including fixed-size subarray
fields. Rank-one structured arrays with scalar and subarray numeric/string fields
can be streamed as immutable record snapshots or loaded eagerly into native-width
numeric, flat byte-string and validated Unicode columns.

## Installation

The initial planned release is **0.1.0**. Its planned Maven coordinates are
**NOT YET PUBLISHED**; do not expect this dependency to resolve from Maven Central:

```xml
<dependency>
    <groupId>com.horako</groupId>
    <artifactId>javanpy</artifactId>
    <version>0.1.0</version>
</dependency>
```

For now, build and install from source using Java 21 or later and Maven:

```sh
git clone https://github.com/horako/javanpy.git
cd javanpy
mvn clean install
```

The current checkout installs `com.horako:javanpy:0.1-SNAPSHOT` into your local
Maven repository. Use `<version>0.1-SNAPSHOT</version>` in your application's
dependency declaration to consume that local build. The planned release number
does not change the current POM version.

## Quick start

Save this complete example as `ReadNpy.java` in a project with the dependency
above. Pass the path to a **float64** (`f8`) NPY file as its sole argument:

```java
import com.horako.javanpy.NpyReader;
import java.io.IOException;
import java.nio.file.Path;

public class ReadNpy {
    public static void main(String[] args) throws IOException {
        if (args.length != 1) {
            throw new IllegalArgumentException("Usage: ReadNpy <float64.npy>");
        }
        try (NpyReader reader = NpyReader.open(Path.of(args[0]))) {
            System.out.println("Shape: " + reader.header().shape());
            while (reader.hasNext()) {
                System.out.println(reader.readDouble());
            }
        }
    }
}
```

Use the accessor matching your dtype, not a generic numeric conversion.
The examples below are snippets: paths, streams and field names stand for your
own data, and standard Java and `com.horako.javanpy` imports are omitted.

## Supported formats and limitations

NPY **1.0, 2.0 and 3.0** are supported. Header parsing uses ASCII for v1/v2
and UTF-8 for v3, with a **1 MiB header limit**. This library reads NPY files;
it does not write arrays or unpack `.npz` archives.

| Dtype / layout | Scalar streaming and eager loading | Structured field support |
| --- | --- | --- |
| Signed int8/16/32/64 (`i1/i2/i4/i8`) | Yes; exact `long` access | Yes |
| Unsigned uint8/16/32 (`u1/u2/u4`) | Yes; exact `long` access | Yes |
| Unsigned uint64 (`u8`) | Yes; exact `BigInteger`, plus eager raw `long` bits | Yes; exact and raw-bit getters |
| float32 / float64 (`f4/f8`) | Yes; `float` / `double` | Yes |
| Boolean (`b1`, `?`) | Yes; zero is false, any nonzero byte is true | No |
| Fixed-width byte strings (`Sn`) | Yes; `byte[]` or explicit strict charset decoding | Yes |
| Fixed-width UTF-32 Unicode (`Un`) | Yes; validated Java `String` | Yes |
| Structured arrays of supported scalar numeric/S/U fields | Separate `openStructured` / `readStructured` APIs | Rank-one values; metadata at any rank |
| Fixed-size subarrays of supported numeric/S/U fields | Separate `openStructured` / `readStructured` APIs | Rank-one parent for values; metadata at any parent rank |
| float16, extended-precision floats, complex | No | No |
| datetime / timedelta | No | No |
| Object / pickle, variable-width `T` / `StringDType` | No; never unpickled | No |
| Standalone void (`V`), nested structures | No | Only unnamed `\|Vn` serialized padding is accepted |

Scalar dtypes support scalars (`shape == ()`), empty arrays, and multidimensional
C- or Fortran-order arrays. Streaming follows physical file order; eager indexing
uses logical coordinates. Little-, big- and native-endian numeric/Unicode
descriptors are supported, including mixed byte orders in structured fields.
`S0` and `U0` are supported, including entirely zero-byte structured records.

Structured fields require unique, nonempty names and a flat descriptor list.
Titles/aliases, named void fields, boolean fields, overlapping/out-of-order
layouts and Python surrogate-valued field names are unsupported. Serialized
padding from NumPy aligned/explicit-offset layouts is supported; alignment is not
inferred. See [structured metadata](#structured-header-metadata) for details.

Value readers require element counts and payload sizes to fit checked `long`
arithmetic. Eager counts must also fit Java array lengths, as must each flat `S`
backing byte array. Nonempty string values are limited to **16 MiB encoded bytes**
and **16 Mi UTF-16 code units** after decoding; empty arrays may retain wider
descriptors. There are no bulk streaming, reshape, or mutable-view APIs.
Eager allocation is **unlimited by default**, not guaranteed to fit the heap;
set an optional [`maxEagerAllocationBytes` budget](#eager-allocation-budgets) or
prefer streaming for large or untrusted inputs.

## Scalar streaming

```java
try (NpyReader reader = NpyReader.open(path)) {
    while (reader.hasNext()) {
        long value = reader.readLong(); // signed integers and uint8/16/32
    }
}
```

`NpyReader.open(Path)` owns its stream; `open(InputStream)` never closes the
caller's stream, even on failure. Closing early does not drain the payload.
Streaming preserves the file's physical C or Fortran order. Select the accessor
matching the dtype: `readUnsignedLong()` returns a `BigInteger` for uint64,
`readFloat()` reads float32, `readDouble()` reads float64, and `readBoolean()`
reads booleans. Incompatible accessors fail before consuming an element.
`hasNext()` checks the declared element count without checking for truncation.
After an I/O or decoding failure, the reader cannot continue; metadata remains available.
`NpyReadOptions.DEFAULT` sets `preserveStringPadding` to false; this option has
an effect only on fixed-width byte strings (`S`).

## Scalar eager arrays

```java
NpyArray array = NpyReader.read(path);
long value = array.getLong(1, 2); // signed integers and uint8/16/32
List<Long> shape = array.shape();
long[] physicalValues = array.toLongArray(); // Independent copy, in file order.
```

`NpyReader.read(InputStream)` never closes the caller's stream, including on
failure. `read(Path)` closes its internally opened stream on success or failure.
Both have overloads accepting `NpyReadOptions`; the padding option has no effect
on numeric or boolean arrays. No buffering or read-ahead is introduced.

`NpyArray` is immutable and safe to share. It exposes `version()`, `header()`,
`dtype()`, immutable `shape()`, `rank()`, `elementCount()` and `fortranOrder()`.
Coordinates use `long` and are logical, zero-based indices for either C or
Fortran order. Scalars take no indices (for example `array.getDouble()`); any
zero dimension makes an array empty with no valid coordinates.

| Dtype | Element accessor | Defensive physical-order export |
| --- | --- | --- |
| Signed integers, uint8/16/32 | `getLong(long...)` | `toLongArray()` |
| uint64 | `getUnsignedLong(long...)` (`BigInteger`), `getUnsignedLongBits(long...)` (`long`) | `toUnsignedLongBitsArray()` |
| float32 | `getFloat(long...)` | `toFloatArray()` |
| float64 | `getDouble(long...)` | `toDoubleArray()` |
| Boolean | `getBoolean(long...)` | `toBooleanArray()` |
| Byte strings (`S`) | `getBytes(long...)`, `getString(Charset, long...)` | `toBytesArray()` (`byte[][]`, deep copy) |
| Unicode (`U`) | `getString(long...)` | `toStringArray()` |

No accessor performs lossy conversion. For uint64, the raw-bit accessor and
export use signed Java `long` values for the same 64 bits; the exact accessor
returns the full unsigned value, allocating a `BigInteger` only on access.
Each export is a new array; changing it cannot change the `NpyArray`. Exports
preserve physical file order, so Fortran exports are **not** flattened C order.
Incompatible accessors/exports throw `IllegalArgumentException` before index
validation. Null indices throw `NullPointerException`, wrong rank throws
`IllegalArgumentException`, and out-of-range coordinates throw
`IndexOutOfBoundsException`.

Scalar eager integers use private `long[]` storage; floats and booleans use `float[]`,
`double[]` and `boolean[]`. Before allocating backing storage or reading payload,
scalar eager reads enforce an optional budget for backing-array content
plus eight bytes per stride (one per dimension). The default is **unlimited**.
Booleans count as one byte,
float32 as four, and float64 and all integers as eight bytes per element.
For numeric/boolean arrays the budget excludes JVM object/array overhead.
Already parsed headers and caller-requested export copies are excluded for all
dtypes. Shape/payload overflow and Java array length limits are also checked.
Oversized arrays raise `IOException`; streaming remains
available for larger datasets. These limits do not guarantee sufficient heap,
and `OutOfMemoryError` is not caught. Truncation raises `EOFException`, original
I/O failures propagate unchanged, and no partially populated array is returned.

### Eager allocation budgets

```java
NpyReadOptions options = NpyReadOptions.builder()
        .preserveStringPadding(true)
        .maxEagerAllocationBytes(512L * 1024 * 1024)
        .build();
NpyArray array = NpyReader.read(path, options);
NpyStructuredArray records = NpyReader.readStructured(structuredPath, options);
```

`NpyReadOptions.DEFAULT`, `new NpyReadOptions(boolean)` and builder defaults
select `Long.MAX_VALUE`, meaning no library-defined aggregate eager allocation
limit for either scalar or structured arrays. The canonical
constructor also accepts `(boolean preserveStringPadding, long maxEagerAllocationBytes)`.
Negative budgets are rejected with `IllegalArgumentException`; zero is a literal
zero-byte allowance. A finite budget is inclusive and applies independently to
each read, not cumulatively across reads. Structured eager loading uses one
aggregate budget across the complete array, not separate budgets per field.
Streaming `open(...)` and `openStructured(...)` ignore this setting while still
honoring `preserveStringPadding`.

Finite budgets use conservative checked estimates and reject insufficient limits
before backing allocation or payload reads. Unlimited mode skips aggregate
estimation, including aggregate-estimate overflow checks, but never skips shape,
payload, array-capacity or per-string validation. Unlimited loading may exhaust
the Java heap; use an explicit budget when processing untrusted input. Neither
mode guarantees available heap. Parsed/derived metadata, unreserved JVM overhead,
caller-requested exports, snapshots and accessor conversions are not budgeted.
Prefer streaming for inputs that need not be materialized, particularly untrusted
or large datasets.

### Eager strings

```java
NpyArray bytes = NpyReader.read(byteStringPath, new NpyReadOptions(true));
byte[] raw = bytes.getBytes(1, 2); // Includes fixed-width trailing padding.
String decoded = bytes.getString(StandardCharsets.UTF_8, 1, 2);
byte[][] independent = bytes.toBytesArray(); // Deep copy, physical file order.

NpyArray unicode = NpyReader.read(unicodePath);
String text = unicode.getString(1, 2);
String[] strings = unicode.toStringArray(); // Independent array, physical order.
```

`S` arrays keep private flat fixed-width bytes. By default, `getBytes`,
`getString(charset, ...)` and each row of `toBytesArray()` strip trailing zero
bytes while retaining embedded zeros. `preserveStringPadding=true` fixes padding
preservation for the array's lifetime. Charset conversion is always explicit,
uses a fresh strict decoder and reports malformed/unmappable sequences,
including incomplete final sequences. Byte trimming precedes conversion:
`S2` bytes `41 00` fail UTF-16LE conversion by default but decode as `"A"` with
padding preserved. Conversion errors leave the immutable array usable; no stream
is involved after loading. Custom decoders receive only a bounded read-only
view, never mutable backing storage.

`U` arrays retain validated Java strings decoded by the same endian-aware
UTF-32 decoder used for streaming. Trailing zero slots are removed; embedded
U+0000 and supplementary characters are preserved. Padding options do not
affect `U`. Invalid Unicode scalars fail the load with `IOException`, and no
partial array is returned.

Both string kinds support scalars, C/Fortran indexing, empty arrays and `S0`/`U0`.
Zero-width values consume no payload bytes. Empty arrays may retain descriptors
wider than the nonempty per-element limit. The existing 16 MiB encoded-element
and 16 Mi UTF-16 decoded-value limits still apply. Charset expansion is checked
conservatively against the declared width, even if trimming would make it fit.

When a finite scalar eager budget is configured, string loads preflight it before
backing allocation or payload reads. In addition to eight bytes per stride, `S` counts its complete
flat byte storage. `U` counts eight bytes per reference plus 96 bytes of
object/backing overhead and the declared encoded width per element (a bound on
worst-case UTF-16 content). Both reserve 64 bytes for backing-array/decoder
scratch overhead. Nonempty `U` additionally reserves
`4 * encodedWidth + 16 * 1024 + 256` bytes for bounded chunk decoding and
conservative builder growth/copying workspace. Empty arrays need no element
workspace. S decoding fills its flat
storage directly through the shared decoder, with no intermediate element array.
These estimates can reject arrays whose actual strings would fit; they are not
a guarantee of available heap. Export copies and requested charset conversions
are caller-requested allocations outside the aggregate load budget.

## Streaming strings

| Accessor | Dtype | Behavior |
| --- | --- | --- |
| `readBytes()` | `S` only | Returns a caller-owned byte array; strips trailing zero bytes by default |
| `readString(charset)` | `S` only | Strictly decodes bytes with the explicit charset, after padding handling |
| `readString()` | `U` only | Decodes endian-aware UTF-32/UCS-4 into a Java `String` |

```java
try (NpyReader reader = NpyReader.open(pathToByteStrings, new NpyReadOptions(true))) {
    while (reader.hasNext()) {
        byte[] value = reader.readBytes(); // Includes all fixed-width padding bytes.
    }
}
```

For `S`, embedded zero bytes are always retained. Set
`preserveStringPadding=true` to retain trailing zero bytes as well.
There is no implicit charset. `readString(StandardCharsets.UTF_8)`, for example,
uses a fresh strict charset decoder per element and reports malformed or
unmappable sequences as `CharacterCodingException` subclasses, never replacement
characters. Padding is removed **before** decoding: `S2` bytes `41 00` are
malformed UTF-16LE after default trimming, but decode as `"A"` when padding is
preserved. Charset state never carries into the next element.

For `U`, supplementary characters become Java surrogate pairs; embedded U+0000
is preserved and trailing zero code-point slots are always removed.
`preserveStringPadding` does not affect `U`. Surrogate-valued slots and values
above U+10FFFF raise `IOException`; Unicode noncharacters are accepted and U+FEFF
is retained as content, not used as a byte-order marker. Native descriptors use
the reading JVM's native byte order.

Zero-width `S0` and `U0` (including `|U0`) return empty values without reading
payload bytes. Element counts still follow the shape, even when the payload has
zero bytes.

Nonempty string arrays have an internal limit of **16 MiB encoded bytes per
element**. Excessive widths are rejected by `open(...)` before payload reads;
empty arrays may have wider descriptors. Returned strings are limited to
**16 Mi UTF-16 code units**. Charset decoding conservatively checks the declared
width times the decoder's maximum expansion before allocating or reading, so an
unusual charset may be rejected even when a particular value would fit. String
storage is allocated only when reading a value, never during `open(...)`.
These limits do not guarantee sufficient heap; `OutOfMemoryError` is not caught.

Incompatible accessors throw `IllegalArgumentException`, a null charset throws
`NullPointerException` on an `S` reader, and compatible reads past exhaustion
throw `NoSuchElementException`. These caller errors do not consume elements or
invalidate the reader. Checks run in this order: reader lifecycle, dtype
compatibility, charset argument, exhaustion. I/O, decoding and decoded-size-limit
failures permanently invalidate the reader; further reads and `hasNext()` throw
`IllegalStateException` with the original failure as cause, even after close.
Closing does not drain the stream.

Parse a header's scalar descriptor explicitly with
`NpyDType.parse(header.descr())`. Header parsing itself remains independent of
dtype validation. The dtype retains the original descriptor and exposes its
kind, declared byte order and item width in bytes. Unicode descriptor widths
count UTF-32 code points, each occupying four bytes. The parser supports signed
and unsigned integers, 32- and 64-bit floats, booleans, and fixed-width byte
and Unicode strings, including zero-width strings.

Malformed or unsupported descriptors raise `IllegalArgumentException`;
`NpyDType.parse` rejects structured and object dtypes. Structured layouts use
the separate metadata and streaming APIs below. An omitted byte-order marker
means native byte order on the reading platform. The `|` marker is accepted
only where byte order is irrelevant: one-byte integers, booleans, byte strings,
and zero-width Unicode strings. Equality and hash codes use the original
descriptor string exactly, so equivalent dtypes with different spellings are
distinct.

## Structured header metadata

```java
try (InputStream input = Files.newInputStream(path)) {
    NpyStructuredHeader header = NpyFormat.readStructuredHeader(input);
    NpyStructuredDType dtype = header.dtype();
    NpyStructuredField field = dtype.field("fp");

    long offset = field.offsetBytes();
    NpyDType scalarType = field.dtype();
    long recordBytes = dtype.itemWidthBytes();
    List<Long> shape = header.shape();
}
```

`readStructuredHeader(InputStream)` reads the complete NPY prefix and header,
leaving the stream exactly at the payload. It never closes the caller's stream,
including on failure, and introduces no buffering or read-ahead. Truncation raises
`EOFException`; original I/O failures propagate unchanged. Invalid or unsupported
headers raise explanatory `IOException`s. The existing 1 MiB header limit and
NPY v1/v2 ASCII and v3 UTF-8 behavior are unchanged.

Supported descriptors are lists of two-item scalar field tuples, for example
`[('xp', '<f8'), ('fp', '<f8')]` or
`[('city', '<U20'), ('population', '<i4'), ('country', '|S2')]`.
Named fields support signed/unsigned integers of 1, 2, 4 or 8 bytes, floats of
4 or 8 bytes, and fixed-width `S`/`U` strings, using existing scalar dtype rules.
`Sn` occupies `n` bytes and `Un` occupies `4 * n` bytes. The mixed example has
offsets 0, 80 and 84, and a complete record width of 86 bytes.
Unicode byte order is retained explicitly; native markers retain native semantics,
and `|U` is valid only for `U0`. No alignment is inferred.

Fixed-size subarrays add a third tuple item, e.g.
`('embedding', '<f4', (128,))`. For this field, `dtype()` is `<f4`,
`subarrayShape()` is the immutable list `[128]`, `isSubarray()` is `true`, and
`itemWidthBytes()` is `512`. The field shape is independent of the parent
shape. A scalar field has an empty `subarrayShape()` and `isSubarray()` is false.
Dimensions can be zero: `(3, 0)` is a subarray occupying no bytes, not a scalar.
NumPy 2.3.3 serializes a constructor shape of `()` as an ordinary two-item
scalar field; a third-item `()` in an input header is rejected.

Unnamed `('', '|Vn')` entries describe leading, inter-field or trailing padding.
Zero padding and leading zeroes in padding/string widths are allowed. Named
`S0` and `U0` fields occupy no bytes and may share offsets. Entirely zero-byte
records such as `[('bytes', '|S0'), ('unicode', '<U0')]` are valid metadata.
Offsets and total record size use checked `long` arithmetic.

Metadata is immutable. `dtype.fields()` preserves declaration order, excluding
padding; `dtype.field(name)` matches the decoded name exactly, without trimming,
case folding or Unicode normalization. Missing names raise
`IllegalArgumentException`; null names raise `NullPointerException`.
`header.descr()` and `dtype.descriptor()` preserve the original descriptor
expression, including whitespace, escapes and padding. Field scalar descriptors
are decoded strings passed to the existing `NpyDType` parser.

Python surrogate-valued Unicode code points (U+D800 through U+DFFF) in field
names are explicitly unsupported and raise `IOException` before conversion to
Java UTF-16. This includes adjacent surrogate-valued escapes that would otherwise
collide with one supplementary character. Ordinary supplementary characters,
including emoji written literally or as a single code-point escape, remain
supported. Scalar-header string parsing is unchanged.

Nested structures (including subarrays of structures), titles/aliases, dictionaries, duplicate or empty
actual field names, named void fields, boolean/object/complex/datetime fields,
overlapping layouts and structures without a named supported field are
unsupported. NumPy offsets-dictionary and `align=True` layouts are supported
through their standard serialized padding, not Python constructor syntax.
Offsets are preserved; an original `align=True` flag cannot be recovered.

This API only inspects metadata: any shape rank is accepted, without computing
element-count or payload-size products or applying eager allocation limits.
Existing `NpyFormat.readHeader(...)`, scalar `NpyReader.open/read(...)`,
`NpyArray`, `NpyHeader` and `NpyDType` contracts are unchanged.

Structured streaming and eager loading remain rank-one only. Both support
fixed-size subarrays, empty parent arrays, and zero-byte records.

## Structured streaming

Open rank-one numeric or mixed numeric/string arrays with `NpyReader.openStructured`:

```java
try (NpyStructuredReader reader = NpyReader.openStructured(
        Path.of("score-calibration-lookup.npy"))) {
    long count = reader.elementCount();
    long recordBytes = reader.dtype().itemWidthBytes();
    long fpOffset = reader.dtype().field("fp").offsetBytes();
    while (reader.hasNext()) {
        NpyRecord record = reader.readRecord();
        double xp = record.getDouble("xp");
        double fp = record.getDouble("fp");
        // Process this independent snapshot.
    }
}
```

The four factory overloads accept `Path` or `InputStream`, with or without
`NpyReadOptions`. The padding option controls structured `S` fields as it does
scalar strings, without affecting numeric or `U` fields. `NpyStructuredReader` exposes `version()`,
`header()`, `dtype()`, immutable `shape()`, `rank()`, `elementCount()` and
`fortranOrder()`. The element count is the original declared count, not the
remaining count. `hasNext()` checks that remaining count without I/O.

Each `readRecord()` consumes one complete record, including leading, inter-field
and trailing padding. Mixed numeric/`S`/`U` types and per-field byte orders are supported.
Padding values are ignored, including nonzero padding. No partial record is
published. The decoder uses reusable scratch space and each snapshot owns its
subarray storage. Neither scales with array length or record padding. The reader
checks payload size and the Java backing-array capacity needed for subarray fields
before reading values. These checks do not guarantee available heap for a large
individual record or for snapshots retained by the caller. Empty rank-one arrays are supported; other
ranks are rejected before payload consumption. Metadata-only parsing still
accepts any rank.

For example, stream `[('city', '<U20'), ('population', '<i4'), ('country', '|S2')]`:

```java
try (NpyStructuredReader reader = NpyReader.openStructured(input)) {
    while (reader.hasNext()) {
        NpyRecord record = reader.readRecord();
        String city = record.getString("city");
        long population = record.getLong("population");
        byte[] country = record.getBytes("country");
        String countryText = record.getString("country", StandardCharsets.US_ASCII);
    }
}
```

`NpyRecord` is immutable and remains valid after subsequent reads, failure or
close. Getters perform no stream I/O and match field names exactly:

| Getter | Compatible field dtype |
| --- | --- |
| `getLong(name)` | i1/i2/i4/i8 or u1/u2/u4, with exact sign/zero extension |
| `getUnsignedLong(name)` | u8, returned exactly as `BigInteger` |
| `getUnsignedLongBits(name)` | u8, raw bits in a signed Java `long` |
| `getFloat(name)` | f4 |
| `getDouble(name)` | f8 |
| `getBytes(name)` | S only, defensive `byte[]` copy with configured padding handling |
| `getString(name)` | U only, decoded and validated during record reading |
| `getString(name, charset)` | S only, strict explicit `Charset` conversion |

Unknown names and incompatible getters throw `IllegalArgumentException`; null
names throw `NullPointerException`. No implicit numeric widening or conversion
is performed beyond the integer access rules above.

For a fixed-size subarray, use the field projection rather than a scalar getter:

```java
try (NpyStructuredReader reader = NpyReader.openStructured(Path.of("profiles.npy"))) {
    while (reader.hasNext()) {
        NpyRecord record = reader.readRecord();
        NpyArray embedding = record.field("embedding");
        float firstComponent = embedding.getFloat(0); // '<f4', shape (128,)
    }
}
```

`field(name)` returns a cached, immutable `NpyArray` with the field dimensions
only, in C order regardless of the parent header's order flag. Exports are
defensive copies. On scalar fields the same method returns a rank-zero array with
one value (for example `record.field("profile_id").getLong()`); this projection
is created only on first access. Existing scalar getters reject subarray fields,
even singletons.

There is no implicit charset for `S`. Trailing zero bytes are stripped by default
or preserved with `new NpyReadOptions(true)`, before charset conversion. `U` uses
the field's byte order and always removes trailing zero code-point slots.
Embedded NUL values are preserved in both kinds. Invalid Unicode scalar values
in `U` fail the record read and permanently invalidate the reader; failed charset
conversion on a completed record leaves the snapshot and reader usable. Lookup
and dtype checks precede charset null/size/conversion checks.

Nonempty string fields retain the scalar 16 MiB per-element byte limit and
16 Mi UTF-16 code-unit conversion limit. Empty arrays allocate no record workspace.
`S0` and `U0` may share offsets, including with a following nonzero-width field.
Entirely zero-byte records consume no stream bytes or probes: the declared shape,
not the remaining payload length, determines their count.

Caller-owned streams remain open, including after reader close or failure.
Path-owned streams close on initialization failure or explicit close. Close is
idempotent and never drains input. Reads after exhaustion throw
`NoSuchElementException`; failed/closed state takes precedence. I/O failures
propagate as the original exception and permanently invalidate the reader;
subsequent reads and `hasNext()` throw `IllegalStateException` with that failure
as cause. Metadata stays available. Distinct cleanup failures are preserved;
an owned stream's close exception identical to an already propagated read
failure is not thrown again, avoiding try-with-resources self-suppression.

There is no automatic buffering, seeking, mark/reset or payload read-ahead.
Concatenated NPY files can be read successively through the same caller stream.

## Structured eager arrays and field extraction

```java
NpyStructuredArray profiles = NpyReader.readStructured(Path.of("profiles.npy"));
NpyArray embeddings = profiles.field("embedding"); // Shape: (recordCount, 128)
float firstComponent = embeddings.getFloat(0, 0);   // Record 0, component 0
NpyArray oneEmbedding = profiles.getRecord(0).field("embedding"); // Shape: (128,)
```

```java
NpyStructuredArray lookup = NpyReader.readStructured(
        Path.of("score-calibration-lookup.npy"));
double[] xp = lookup.field("xp").toDoubleArray();
double[] fp = lookup.field("fp").toDoubleArray();

NpyArray column = lookup.field("xp"); // The same immutable column on every call.
NpyRecord record = lookup.getRecord(1000); // A snapshot allocated only on request.
double value = record.getDouble("fp");

NpyStructuredArray places = NpyReader.readStructured(placesPath);
String[] cities = places.field("city").toStringArray(); // U column.
long population = places.field("population").getLong(0);
byte[][] countries = places.field("country").toBytesArray(); // Deep S copies.
String country = places.field("country").getString(StandardCharsets.US_ASCII, 0);
String city = places.getRecord(0).getString("city");
```

`readStructured` accepts `Path` or `InputStream`, with or without `NpyReadOptions`.
Options control `S` trailing padding and have no effect on numeric or `U` fields.
Caller-owned streams remain
open on success and failure; path-owned streams close on every eager exit.
Original I/O failures retain their identity; distinct cleanup failures are
suppressed without attempting self-suppression. No buffering, seeking, read-ahead
or draining is introduced.

`NpyStructuredArray` is immutable and exposes `version()`, `header()`, `dtype()`,
immutable `shape()`, `rank()`, `elementCount()`, `fortranOrder()`, `field(name)`
and `getRecord(long...)`. It supports rank-one numeric/`S`/`U` structured arrays,
including empty arrays, zero-width fields and entirely zero-byte records.
Record counts follow the shape, not payload size. It shares structured streaming's
dtype, byte-order, padding and per-element string limits. Other ranks, nested
structures and the unsupported field kinds listed above remain rejected.

The parent retains the **original structured header**. Each field is an existing
immutable `NpyArray` with a **derived scalar header**: its descriptor/dtype is the
field's base dtype. The projection preserves the parent version. Scalar fields
retain the parent shape and order flag. Subarray fields append their dimensions
to the parent shape and use C order, regardless of the parent flag. Flattened
exports follow physical record order, then C order within each record.
A field projection is not a separately parsed NPY file. `field(name)`
matches names exactly and returns the same object without copying any column.
Unknown names raise `IllegalArgumentException`; null names raise
`NullPointerException`.

Field arrays support the existing scalar typed accessors and defensive exports.
Structured integer columns use native-width backing: i1/u1 use `byte[]`, i2/u2
use `short[]`, i4/u4 use `int[]`, and i8/u8 use `long[]`; f4/f8 use
`float[]`/`double[]`. Unsigned bit patterns are preserved, with sign extension,
unsigned widening and exact/raw uint64 access following the existing rules.
Completed columns transfer into `NpyArray` without cloning, and no mutable
backing escapes. Existing scalar eager integer storage and accounting remain
`long[]`-based.

`S` columns retain full fixed-width payloads in private flat `byte[]` storage;
`getBytes` and `toBytesArray` return independent padding-adjusted copies.
`U` columns retain validated immutable strings in private `String[]` storage;
`toStringArray` copies the reference array. S charset conversion is explicit and
strict, using a fresh decoder and bounded read-only input. Its conservative size
check uses the declared width even for a trimmed eager record snapshot.
Malformed charset input fails only the getter, without changing the array.
Embedded NUL values remain content; U trailing zero slots are always removed.

`getRecord` checks coordinates with the same null/rank/bounds semantics as
`NpyArray`, then constructs an independent immutable snapshot. Eager loading does
not allocate a record object per element: subarrays decode directly into the final
columns, while scalar fields retain reusable per-record staging. The eager array
is published only after all records and padding succeed. An explicitly requested
snapshot copies just that record's subarrays. Exports and snapshots perform no
input I/O and cannot mutate the parent or its columns.

By default, structured eager loading has no aggregate allocation limit. When a
finite `maxEagerAllocationBytes` is configured, checked arithmetic enforces the
following conservative estimate for scalar-field layouts at or below that budget before any column
allocation or payload read:

```text
8*r + 64*(s+u) + N*D
+ (N == 0 ? 0 :
    8*F + 8
    + (s == 0 ? 0 : 8*F + S)
    + (u == 0 ? 0 : 8*F + 4*W + 16*1024 + 256))

D = sum(numeric native widths) + S + sum_U(encodedWidth + 104)
```

Here `N` is record count, `F` named field count, `r` rank (one), `s`/`u` the
numbers of S/U fields, `S` the sum of S encoded widths, and `W` the largest U
encoded width. Each U value reserves its encoded width for worst-case UTF-16
content plus 104 bytes (eight for a reference and 96 for object/backing overhead).
Each string column reserves another 64 bytes of array/staging overhead.
Scalar strides are shared and counted once. Nonempty reader workspace includes numeric
slots/scratch, field-indexed S/U references, reusable S buffers and one peak U
decode workspace; immutable U values are reused directly in their columns.
For subarray layouts the same aggregate budget counts every expanded element
and each subarray column's strides, plus a shared table of per-record subarray
lengths. Subarrays skip scalar string staging and use a shared decode chunk
for nonzero-width `U` elements. The peak Unicode workspace is based on the
largest decoded element, not on the full record or its padding.
For empty arrays `N*D` is zero without evaluating element-width arithmetic, and
no record workspace is allocated. Numeric-only accounting uses native column
widths and the same shared-stride/decoder-workspace terms.

Serialized padding affects checked payload length and must be consumed, but is
not retained in columns. Parsed/derived metadata, unreserved JVM object/array
overhead, caller-requested exports, snapshots and charset conversions are excluded.
Unlimited mode skips this aggregate estimate entirely, including aggregate
overflow checks. In both modes, serialized payload arithmetic, each Java array
capacity (including every flat S backing array), rank-one value restrictions,
field offsets/padding and per-element encoded/decoded string limits remain
validated independently before loading. Allocation-limit failures raise
explanatory `IOException`s; no partially populated array is returned.
Conservative estimates may reject data whose actual
strings would fit; they do not guarantee sufficient heap. `OutOfMemoryError` is
not recovered from.

## InputStream buffering and performance

Current header and payload reads operate one byte at a time, so unbuffered file
streams can be significantly slower when reading large arrays. javanpy
deliberately leaves buffering decisions to the caller, including buffer size
and stream composition:

```java
try (InputStream input = new BufferedInputStream(
        Files.newInputStream(path), 64 * 1024);
     NpyReader reader = NpyReader.open(input)) {

    while (reader.hasNext()) {
        float value = reader.readFloat();
        // Process value
    }
}
```

In an illustrative local benchmark using a 3932 × 3932 float32 matrix
(approximately 59 MiB), an unbuffered `InputStream` took 23.480 seconds,
while a `BufferedInputStream` with a 64 KiB buffer took 0.308 seconds, an
observed speedup of approximately 76×. These observations are
environment-specific, not guaranteed performance characteristics.

An externally buffered stream may prefetch data beyond the NPY payload. If
additional data follows the payload, continue reading through the same buffered
stream.

## Contributing

Use Java 21 or later and Maven. Open an
[issue](https://github.com/horako/javanpy/issues) for a bug report or proposed
change, and submit a [pull request](https://github.com/horako/javanpy/pulls)
targeting `main` with relevant tests and documentation.
Before submitting, run:

```sh
mvn clean verify
```

The build compiles for Java 21. When testing on a newer JDK, state the actual
version; it does not replace running on Java 21. Python and NumPy are optional
and needed only for [fixture regeneration](#regenerating-npy-test-fixtures), not
for the Maven tests. Follow [AGENTS.md](AGENTS.md) when using a coding agent.
Design and implementation details are in [docs/architecture.md](docs/architecture.md).
Maintainer release instructions are in [docs/releasing.md](docs/releasing.md).

## Versioning

The initial planned public release is **0.1.0**. Before 1.0, breaking API changes
may occur in future minor versions (for example, 0.1.x to 0.2.0). Changes,
including breaking changes and migration guidance where needed, should be
documented in release notes.

## Regenerating NPY test fixtures

The checked-in `.npy` fixtures under
`src/test/resources/com/horako/javanpy/npy-header/`,
`src/test/resources/com/horako/javanpy/npy-values/` and
`src/test/resources/com/horako/javanpy/npy-structured/` were generated with NumPy
2.3.3. Regenerate them with an isolated Python environment:

```sh
python3 -m venv .venv-npy-fixtures
. .venv-npy-fixtures/bin/activate
python -m pip install numpy==2.3.3
python tools/generate_npy_fixtures.py
deactivate
```

Python and NumPy are needed only to regenerate the committed binary fixtures;
the Java tests load those resources and run with Maven alone.
The object and `StringDType` rejection fixtures contain pickle payloads generated
from fixed test values; the Java reader rejects their headers without reading or
deserializing those payloads. To regenerate only these two fixtures, run
`python tools/generate_npy_fixtures.py --unsupported-only` in the same environment.
To regenerate only the fixed-width string fixtures, use
`python tools/generate_npy_fixtures.py --strings-only`. They include byte padding,
non-UTF-8 bytes, Czech diacritics, supplementary Unicode, both Unicode byte orders,
true zero-width arrays, and C/Fortran matrices in NPY versions 1 through 3.
To regenerate only the eager empty and asymmetric rank-four C/Fortran fixtures,
use `python tools/generate_npy_fixtures.py --eager-only`. Eager scalar tests
reuse the existing NumPy-generated `v1_scalar.npy` fixture.
To regenerate all 41 structured fixtures, use
`python tools/generate_npy_fixtures.py --structured-only`. These include a
synthetic 2,001-record `xp`/`fp` calibration layout in all three NPY versions,
every supported numeric width, mixed byte orders, escaped/Unicode names, empty
arrays, and explicit/aligned padding. Calibration values are deterministic test
data, not a copy of the production lookup. Eight subarray fixtures cover the
three Issue #30 layouts, multidimensional string/numeric fields, padding,
empty shapes, shared offsets and native-width numeric streaming.
To regenerate only structured streaming fixtures, use
`python tools/generate_npy_fixtures.py --structured-streaming-only`. These add
signed/unsigned boundaries, floating-point raw-bit cases in little-, big- and
mixed-endian layouts, and nonzero explicit/aligned padding.
To regenerate only the fifteen structured string fixtures, use
`python tools/generate_npy_fixtures.py --structured-strings-only`. They cover
mixed numeric/`S`/`U` fields, both Unicode byte orders, zero-width fields,
zero-byte records and empty arrays in NPY v1/v2/v3, plus nonzero explicit padding.
Additional value fixtures cover embedded NUL, arbitrary/non-UTF-8 byte strings,
Czech text, supplementary Unicode, noncharacters and zero-width fields immediately
before a numeric field. Unicode fixture descriptors use explicit byte order,
including `<U0`, for host-independent serialization; synthetic Java headers
independently cover native byte order.

Check that both the default and `--structured-only` generation paths include all
41 structured fixtures and reproduce their checked-in bytes without writing files:

```sh
python -B -m unittest discover -s tools -p 'test_generate_npy_fixtures.py'
```

This optional regeneration check requires the same NumPy environment; it is not
part of the Maven test runtime.

## License

This project is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
