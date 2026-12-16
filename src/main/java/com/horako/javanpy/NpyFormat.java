package com.horako.javanpy;

import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.Charset;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Utilities for reading NPY file headers.
 */
public final class NpyFormat {
    private static final int MAX_HEADER_SIZE = 1024 * 1024;
    private static final Charset ASCII = StandardCharsets.US_ASCII;
    private static final byte[] MAGIC = {
            (byte) 0x93, 'N', 'U', 'M', 'P', 'Y'
    };

    private NpyFormat() {
    }

    /**
     * Reads and validates the eight-byte NPY magic and version prefix.
     * The input stream remains open and is positioned immediately after the prefix.
     *
     * @param input the stream to read
     * @return the supported NPY version
     * @throws EOFException if the complete eight-byte prefix is not available
     * @throws IOException if the magic prefix is invalid or the version is unsupported
     */
    public static NpyVersion readVersion(InputStream input) throws IOException {
        Objects.requireNonNull(input, "input");

        byte[] magic = new byte[MAGIC.length];
        if (readExact(input, magic) != magic.length) {
            throw truncatedHeader();
        }
        for (int i = 0; i < MAGIC.length; i++) {
            if (magic[i] != MAGIC[i]) {
                throw new IOException("Invalid NPY magic prefix");
            }
        }

        byte[] version = new byte[2];
        if (readExact(input, version) != version.length) {
            throw truncatedHeader();
        }

        int major = Byte.toUnsignedInt(version[0]);
        int minor = Byte.toUnsignedInt(version[1]);
        for (NpyVersion supported : NpyVersion.values()) {
            if (supported.major() == major && supported.minor() == minor) {
                return supported;
            }
        }
        throw new IOException("Unsupported NPY format version: " + major + "." + minor);
    }

    /**
     * Reads and validates an NPY header, leaving the input positioned at the array data.
     * The input stream remains open. This scalar-header entry point rejects
     * structured descriptors; use {@link #readStructuredHeader(InputStream)}
     * for structured metadata. Scalar descriptor strings are retained without
     * validating value support; use {@link NpyDType#parse(String)} for that.
     *
     * @param input the stream positioned at the beginning of an NPY file
     * @return the metadata declared by the NPY header
     * @throws EOFException if the version prefix, header length, or header is truncated
     * @throws IOException if the file or header is invalid or unsupported
     */
    public static NpyHeader readHeader(InputStream input) throws IOException {
        Objects.requireNonNull(input, "input");

        NpyVersion version = readVersion(input);
        return readHeader(input, version);
    }

    static NpyHeader readHeader(InputStream input, NpyVersion version) throws IOException {
        ParsedHeader header = new HeaderParser(readHeaderText(input, version)).parse(false);
        return new NpyHeader(header.descr(), header.fortranOrder(), header.shape());
    }

    /**
     * Reads a structured NPY header, leaving the input at the payload.
     * The caller's stream remains open, including on failure. No buffering,
     * seeking, payload reads, or payload-size validation is performed.
     *
     * <p>Supports lists of named scalar numeric, {@code S} and {@code U} field tuples
     * and unnamed {@code |Vn} padding entries, including zero-width string fields
     * and zero-byte records. Structured streaming and eager loading support these
     * fields in rank-one arrays; metadata inspection accepts any rank.
     * Nested structures, subarrays,
     * titles and other field kinds are rejected. Field names containing Python surrogate-valued
     * Unicode code points are unsupported; ordinary supplementary characters are
     * accepted. Shape metadata may have any rank.</p>
     *
     * @param input the stream positioned at the beginning of an NPY file
     * @return immutable structured metadata, preserving the descriptor expression
     * @throws NullPointerException if input is null
     * @throws EOFException if the prefix, length, or header is truncated
     * @throws IOException if the file, descriptor, or layout is invalid or unsupported
     */
    public static NpyStructuredHeader readStructuredHeader(InputStream input) throws IOException {
        Objects.requireNonNull(input, "input");
        NpyVersion version = readVersion(input);
        return readStructuredHeader(input, version);
    }

    static NpyStructuredHeader readStructuredHeader(InputStream input, NpyVersion version) throws IOException {
        ParsedHeader header = new HeaderParser(readHeaderText(input, version)).parse(true);
        return new NpyStructuredHeader(header.structuredDType(), header.fortranOrder(), header.shape());
    }

    private static String readHeaderText(InputStream input, NpyVersion version) throws IOException {
        int lengthFieldSize = version == NpyVersion.V1_0 ? 2 : 4;
        byte[] lengthBytes = new byte[lengthFieldSize];
        if (readExact(input, lengthBytes) != lengthBytes.length) {
            throw new EOFException("Truncated NPY header length");
        }

        long headerSize = readUnsignedLittleEndian(lengthBytes);
        if (headerSize > MAX_HEADER_SIZE) {
            throw new IOException("NPY header exceeds maximum size of " + MAX_HEADER_SIZE + " bytes");
        }

        byte[] headerBytes = new byte[(int) headerSize];
        int headerBytesRead = readExact(input, headerBytes);
        if (headerBytesRead != headerSize) {
            throw new EOFException("Truncated NPY header: expected " + headerSize
                    + " bytes, received " + headerBytesRead);
        }

        Charset encoding = version == NpyVersion.V3_0 ? StandardCharsets.UTF_8 : ASCII;
        String header = decodeHeader(headerBytes, encoding);
        if (!header.endsWith("\n")) {
            throw new IOException("NPY header must end with a newline");
        }
        return header;
    }

    private static int readExact(InputStream input, byte[] bytes) throws IOException {
        // InputStream's default bulk read can suppress an IOException after a partial read.
        int count = 0;
        while (count < bytes.length) {
            int value = input.read();
            if (value < 0) {
                break;
            }
            bytes[count++] = (byte) value;
        }
        return count;
    }

    private static long readUnsignedLittleEndian(byte[] bytes) {
        ByteBuffer buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        return bytes.length == 2 ? Short.toUnsignedInt(buffer.getShort())
                : Integer.toUnsignedLong(buffer.getInt());
    }

    private static String decodeHeader(byte[] bytes, Charset encoding) throws IOException {
        try {
            return encoding.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(bytes))
                    .toString();
        } catch (CharacterCodingException exception) {
            throw new IOException("NPY header is not valid " + encoding.name(), exception);
        }
    }

    private static EOFException truncatedHeader() {
        return new EOFException("Truncated NPY header: expected an 8-byte magic and version prefix");
    }

    private record ParsedHeader(String descr, NpyStructuredDType structuredDType,
                                boolean fortranOrder, List<Long> shape) {
    }

    private static final class HeaderParser {
        private final String text;
        private final Set<String> fields = new HashSet<>();
        private int position;

        private HeaderParser(String text) {
            this.text = text;
        }

        private ParsedHeader parse(boolean structured) throws IOException {
            expect('{');
            skipWhitespace();

            String descr = null;
            NpyStructuredDType structuredDType = null;
            Boolean fortranOrder = null;
            List<Long> shape = null;
            if (!consume('}')) {
                while (true) {
                    String field = parseString();
                    if (!fields.add(field)) {
                        throw error("Duplicate NPY header field: " + field);
                    }
                    expect(':');

                    switch (field) {
                        case "descr" -> {
                            if (structured) {
                                structuredDType = parseStructuredDescr();
                                descr = structuredDType.descriptor();
                            } else {
                                descr = parseDescr();
                            }
                        }
                        case "fortran_order" -> fortranOrder = parseFortranOrder();
                        case "shape" -> shape = parseShape();
                        default -> throw error("Unsupported NPY header field: " + field);
                    }

                    skipWhitespace();
                    if (consume('}')) {
                        break;
                    }
                    expect(',');
                    skipWhitespace();
                    if (consume('}')) {
                        break;
                    }
                }
            }

            skipWhitespace();
            if (position != text.length()) {
                throw error("Unexpected content after NPY header dictionary");
            }
            if (descr == null) {
                throw error("Missing required NPY header field: descr");
            }
            if (fortranOrder == null) {
                throw error("Missing required NPY header field: fortran_order");
            }
            if (shape == null) {
                throw error("Missing required NPY header field: shape");
            }

            return new ParsedHeader(descr, structuredDType, fortranOrder, shape);
        }

        private String parseDescr() throws IOException {
            skipWhitespace();
            if (peek() == '[') {
                throw error("Structured dtype descriptors are not supported");
            }
            return parseString();
        }

        private NpyStructuredDType parseStructuredDescr() throws IOException {
            skipWhitespace();
            int start = position;
            if (!consume('[')) {
                throw error("Structured dtype descriptor must be a list of field tuples; "
                        + "scalar, dictionary and tuple dtype forms are not supported");
            }
            List<NpyStructuredField> recordFields = new ArrayList<>();
            long offset = 0;
            skipWhitespace();
            if (!consume(']')) {
                while (true) {
                    expect('(');
                    skipWhitespace();
                    if (peek() == '(') {
                        throw error("Structured field titles and aliases are not supported");
                    }
                    String name = parseString(true);
                    expect(',');
                    skipWhitespace();
                    if (peek() == '[' || peek() == '(' || peek() == '{') {
                        throw error("Nested structures and tuple or dictionary field dtypes are not supported");
                    }
                    String scalar = parseString();
                    List<Long> subarrayShape = List.of();
                    skipWhitespace();
                    if (consume(',')) {
                        skipWhitespace();
                        if (peek() != ')') {
                            if (name.isEmpty()) {
                                throw error("Unnamed padding fields cannot have a subarray shape");
                            }
                            subarrayShape = parseShape("Structured subarray shape");
                            if (subarrayShape.isEmpty()) {
                                throw error("Structured subarray shape must have at least one dimension");
                            }
                            skipWhitespace();
                            consume(',');
                        }
                    }
                    expect(')');
                    try {
                        long width;
                        if (name.isEmpty()) {
                            width = parsePaddingWidth(scalar);
                        } else {
                            NpyDType dtype = NpyDType.parse(scalar);
                            NpyStructuredField field = new NpyStructuredField(name, dtype, offset, subarrayShape);
                            recordFields.add(field);
                            width = field.itemWidthBytes();
                        }
                        offset = Math.addExact(offset, width);
                    } catch (IllegalArgumentException | ArithmeticException exception) {
                        throw error("Invalid or unsupported structured field: " + exception.getMessage(), exception);
                    }
                    skipWhitespace();
                    if (consume(']')) {
                        break;
                    }
                    expect(',');
                    skipWhitespace();
                    if (consume(']')) {
                        break;
                    }
                }
            }
            try {
                return new NpyStructuredDType(text.substring(start, position), recordFields, offset);
            } catch (IllegalArgumentException exception) {
                throw error(exception.getMessage(), exception);
            }
        }

        private long parsePaddingWidth(String descriptor) throws IOException {
            if (!descriptor.startsWith("|V") || descriptor.length() == 2) {
                throw error("Unnamed fields must be padding with a |Vn descriptor");
            }
            long width = 0;
            for (int i = 2; i < descriptor.length(); i++) {
                char digit = descriptor.charAt(i);
                if (!isDigit(digit)) {
                    throw error("Padding width must contain only ASCII digits");
                }
                int value = digit - '0';
                if (width > (Long.MAX_VALUE - value) / 10) {
                    throw error("Padding width exceeds the supported long range");
                }
                width = width * 10 + value;
            }
            return width;
        }

        private boolean parseFortranOrder() throws IOException {
            skipWhitespace();
            if (consumeWord("True")) {
                return true;
            }
            if (consumeWord("False")) {
                return false;
            }
            throw error("NPY header field fortran_order must be a boolean");
        }

        private List<Long> parseShape() throws IOException {
            return parseShape("NPY header field shape");
        }

        private List<Long> parseShape(String label) throws IOException {
            expect('(');
            skipWhitespace();
            List<Long> dimensions = new ArrayList<>();
            if (consume(')')) {
                return dimensions;
            }

            while (true) {
                dimensions.add(parseDimension());
                skipWhitespace();
                if (consume(',')) {
                    skipWhitespace();
                    if (consume(')')) {
                        return dimensions;
                    }
                } else if (dimensions.size() > 1 && consume(')')) {
                    return dimensions;
                } else {
                    throw error(label + " must be a tuple");
                }
            }
        }

        private long parseDimension() throws IOException {
            skipWhitespace();
            if (consume('-')) {
                throw error("NPY shape dimensions must be nonnegative");
            }
            consume('+');
            int start = position;
            while (position < text.length() && isDigit(text.charAt(position))) {
                position++;
            }
            if (start == position) {
                throw error("Expected a nonnegative integer shape dimension");
            }
            if (position - start > 1 && text.charAt(start) == '0') {
                throw error("NPY shape dimensions must not contain leading zeros");
            }

            try {
                return Long.parseLong(text.substring(start, position));
            } catch (NumberFormatException exception) {
                throw new IOException("NPY shape dimension exceeds the supported long range", exception);
            }
        }

        private String parseString() throws IOException {
            return parseString(false);
        }

        private String parseString(boolean structuredName) throws IOException {
            skipWhitespace();
            if (position >= text.length()
                    || (text.charAt(position) != '\'' && text.charAt(position) != '"')) {
                throw error("Expected a quoted string");
            }

            char quote = text.charAt(position++);
            StringBuilder value = new StringBuilder();
            while (position < text.length()) {
                char character = text.charAt(position++);
                if (character == quote) {
                    return value.toString();
                }
                if (character == '\\') {
                    if (position >= text.length()) {
                        throw error("Unterminated escape in quoted string");
                    }
                    char escaped = text.charAt(position++);
                    switch (escaped) {
                        case '\\', '\'', '"' -> value.append(escaped);
                        case 'a' -> value.append('\u0007');
                        case 'b' -> value.append('\b');
                        case 'f' -> value.append('\f');
                        case 'n' -> value.append('\n');
                        case 'r' -> value.append('\r');
                        case 't' -> value.append('\t');
                        case 'v' -> value.append('\u000b');
                        case 'x' -> value.append((char) parseHexEscape(2, "hexadecimal"));
                        case 'u' -> appendUnicodeCodePoint(value,
                                (int) parseHexEscape(4, "Unicode"), structuredName);
                        case 'U' -> {
                            long codePoint = parseHexEscape(8, "Unicode");
                            if (codePoint > Character.MAX_CODE_POINT) {
                                throw error("Malformed Unicode escape: code point is out of range");
                            }
                            appendUnicodeCodePoint(value, (int) codePoint, structuredName);
                        }
                        case 'N' -> appendUnicodeCodePoint(value, parseNamedUnicodeEscape(), structuredName);
                        case '0', '1', '2', '3', '4', '5', '6', '7' ->
                                value.append((char) parseOctalEscape(escaped));
                        case '\n' -> {
                        }
                        case '\r' -> {
                            if (position < text.length() && text.charAt(position) == '\n') {
                                position++;
                            }
                        }
                        default -> throw error("Unsupported escape sequence: \\" + escaped);
                    }
                } else {
                    if (character == '\n' || character == '\r') {
                        throw error("Unterminated quoted string");
                    }
                    value.append(character);
                }
            }
            throw error("Unterminated quoted string");
        }

        private void appendUnicodeCodePoint(StringBuilder value, int codePoint,
                                            boolean structuredName) throws IOException {
            if (structuredName && codePoint >= Character.MIN_SURROGATE
                    && codePoint <= Character.MAX_SURROGATE) {
                throw error("Structured field names containing surrogate-valued Unicode code points "
                        + "(U+" + Integer.toHexString(codePoint) + ") are not supported");
            }
            value.appendCodePoint(codePoint);
        }

        private long parseHexEscape(int digitCount, String escapeName) throws IOException {
            if (text.length() - position < digitCount) {
                throw error("Malformed " + escapeName + " escape: expected "
                        + digitCount + " hexadecimal digits");
            }
            long value = 0;
            for (int i = 0; i < digitCount; i++) {
                int digit = hexValue(text.charAt(position++));
                if (digit < 0) {
                    throw error("Malformed " + escapeName + " escape: expected "
                            + digitCount + " hexadecimal digits");
                }
                value = value * 16 + digit;
            }
            return value;
        }

        private int parseNamedUnicodeEscape() throws IOException {
            if (!consume('{')) {
                throw error("Malformed Unicode name escape: expected '{'");
            }
            int start = position;
            while (position < text.length() && text.charAt(position) != '}') {
                position++;
            }
            if (position == text.length() || position == start) {
                throw error("Malformed Unicode name escape");
            }
            String name = text.substring(start, position++);
            try {
                return Character.codePointOf(name);
            } catch (IllegalArgumentException exception) {
                throw error("Malformed Unicode name escape: unknown character name");
            }
        }

        private int parseOctalEscape(char firstDigit) {
            int value = firstDigit - '0';
            int digits = 1;
            while (digits < 3 && position < text.length()) {
                char character = text.charAt(position);
                if (character < '0' || character > '7') {
                    break;
                }
                value = value * 8 + character - '0';
                position++;
                digits++;
            }
            return value;
        }

        private static int hexValue(char character) {
            if (character >= '0' && character <= '9') {
                return character - '0';
            }
            if (character >= 'a' && character <= 'f') {
                return character - 'a' + 10;
            }
            if (character >= 'A' && character <= 'F') {
                return character - 'A' + 10;
            }
            return -1;
        }

        private boolean consumeWord(String word) {
            if (!text.startsWith(word, position)) {
                return false;
            }
            int end = position + word.length();
            if (end < text.length() && isIdentifierCharacter(text.charAt(end))) {
                return false;
            }
            position = end;
            return true;
        }

        private void expect(char expected) throws IOException {
            skipWhitespace();
            if (!consume(expected)) {
                throw error("Expected '" + expected + "'");
            }
        }

        private boolean consume(char expected) {
            if (position < text.length() && text.charAt(position) == expected) {
                position++;
                return true;
            }
            return false;
        }

        private char peek() {
            return position < text.length() ? text.charAt(position) : '\0';
        }

        private void skipWhitespace() {
            while (position < text.length() && isStructuralWhitespace(text.charAt(position))) {
                position++;
            }
        }

        private static boolean isStructuralWhitespace(char character) {
            return character == ' ' || character == '\t' || character == '\f'
                    || character == '\n' || character == '\r';
        }

        private IOException error(String message) {
            return new IOException(message + " at header offset " + position);
        }

        private IOException error(String message, Throwable cause) {
            return new IOException(message + " at header offset " + position, cause);
        }

        private static boolean isDigit(char character) {
            return character >= '0' && character <= '9';
        }

        private static boolean isIdentifierCharacter(char character) {
            return Character.isLetterOrDigit(character) || character == '_';
        }
    }
}
