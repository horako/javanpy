package com.horako.javanpy;

/**
 * Immutable options for reading an NPY array.
 *
 * @param preserveStringPadding whether to preserve trailing NUL padding in
 *                              fixed-width {@code S} byte strings, before
 *                              optional charset decoding; does not affect {@code U}
 */
public record NpyReadOptions(boolean preserveStringPadding) {
    /** Default options, which strip trailing byte-string padding. */
    public static final NpyReadOptions DEFAULT = new NpyReadOptions(false);
}
