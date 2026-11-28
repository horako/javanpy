# javanpy

Java library for reading NumPy .npy files

The library reads and validates NPY metadata headers and scalar dtype descriptors,
and streams numeric, boolean and fixed-width string values in physical file order.
Eager arrays are not implemented.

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
