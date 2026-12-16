package com.horako.javanpy;

/** Native-width backing arrays shared by structured columns and record projections. */
final class NpyStructuredStorage {
    // Leave room for JVM array headers; this is a per-array capacity, not a byte budget.
    static final int MAX_SUBARRAY_LENGTH = Integer.MAX_VALUE - 8;

    private NpyStructuredStorage() {
    }

    static Object allocate(NpyDType type, int length) {
        return switch (type.kind()) {
            case SIGNED_INTEGER, UNSIGNED_INTEGER -> switch ((int) type.itemWidthBytes()) {
                case 1 -> new byte[length];
                case 2 -> new short[length];
                case 4 -> new int[length];
                case 8 -> new long[length];
                default -> throw new IllegalArgumentException("Unsupported integer field width");
            };
            case FLOAT -> type.itemWidthBytes() == Float.BYTES ? new float[length] : new double[length];
            case BYTE_STRING -> new byte[Math.toIntExact(length * type.itemWidthBytes())];
            case UNICODE -> new String[length];
            default -> throw new IllegalArgumentException("Unsupported structured field dtype");
        };
    }

    static void storeNumeric(Object storage, int index, long bits) {
        switch (storage) {
            case byte[] values -> values[index] = (byte) bits;
            case short[] values -> values[index] = (short) bits;
            case int[] values -> values[index] = (int) bits;
            case long[] values -> values[index] = bits;
            case float[] values -> values[index] = NpyNumericDecoder.floatFromBits(bits);
            case double[] values -> values[index] = NpyNumericDecoder.doubleFromBits(bits);
            default -> throw new IllegalStateException("Invalid numeric structured storage");
        }
    }
}
