# javanpy

Java library for reading NumPy .npy files

The library reads and validates NPY metadata headers and scalar dtype descriptors,
and streams numeric, boolean and fixed-width string values in physical file order.
Numeric, boolean, and fixed-width string arrays can also be loaded eagerly for
multidimensional access.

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

## Eager arrays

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

All integers use private `long[]` storage; floats and booleans use `float[]`,
`double[]` and `boolean[]`. Before allocating backing storage or reading payload,
eager reads enforce an internal **256 MiB** budget for backing-array content
plus eight bytes per stride (one per dimension). Booleans count as one byte,
float32 as four, and float64 and all integers as eight bytes per element.
For numeric/boolean arrays the budget excludes JVM object/array overhead.
Already parsed headers and caller-requested export copies are excluded for all
dtypes. Shape/payload overflow and Java array length limits are also checked.
Oversized arrays raise `IOException`; streaming remains
available for larger datasets. These limits do not guarantee sufficient heap,
and `OutOfMemoryError` is not caught. Truncation raises `EOFException`, original
I/O failures propagate unchanged, and no partially populated array is returned.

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

String loads preflight the same **256 MiB** budget before backing allocation or
payload reads. In addition to eight bytes per stride, `S` counts its complete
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
structured and object dtypes are not supported. An omitted byte-order marker
means native byte order on the reading platform. The `|` marker is accepted
only where byte order is irrelevant: one-byte integers, booleans, byte strings,
and zero-width Unicode strings. Equality and hash codes use the original
descriptor string exactly, so equivalent dtypes with different spellings are
distinct.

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

## Requirements

- Java 21
- Maven

## Build and test

Run the unit tests with:

```sh
mvn test
```

Build the project with:

```sh
mvn package
```

## Regenerating NPY test fixtures

The checked-in `.npy` fixtures under
`src/test/resources/com/horako/javanpy/npy-header/` and
`src/test/resources/com/horako/javanpy/npy-values/` were generated with NumPy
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
