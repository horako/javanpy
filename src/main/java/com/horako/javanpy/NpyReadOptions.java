package com.horako.javanpy;

/**
 * Immutable options for reading an NPY array.
 *
 * <p>The eager budget applies independently to each scalar or structured eager read, not to
 * streaming or subsequent exports. Unlimited loading may exhaust the Java heap;
 * use an explicit budget for untrusted input. Structured arrays use one aggregate
 * budget across all fields, not independent per-field budgets. Conservative
 * estimates do not guarantee available heap; array capacities and per-element
 * string limits apply even with an unlimited budget.</p>
 *
 * @param preserveStringPadding whether to preserve trailing NUL padding in
 *                              fixed-width {@code S} byte strings, before
 *                              optional charset decoding; does not affect {@code U}
 * @param maxEagerAllocationBytes inclusive conservative eager allocation
 *                                budget; {@link Long#MAX_VALUE} means unlimited,
 *                                zero is a literal zero-byte budget
 */
public record NpyReadOptions(boolean preserveStringPadding, long maxEagerAllocationBytes) {
    /** Default options: strip byte-string padding, with no aggregate eager budget. */
    public static final NpyReadOptions DEFAULT = new NpyReadOptions(false);

    /**
     * Creates options with a nonnegative eager allocation budget.
     *
     * @throws IllegalArgumentException if the budget is negative
     */
    public NpyReadOptions {
        checkedBudget(maxEagerAllocationBytes);
    }

    /** Creates padding options with no aggregate eager allocation budget. */
    public NpyReadOptions(boolean preserveStringPadding) {
        this(preserveStringPadding, Long.MAX_VALUE);
    }

    /** Returns a new builder initialized to {@link #DEFAULT}. */
    public static Builder builder() {
        return new Builder();
    }

    private static long checkedBudget(long bytes) {
        if (bytes < 0) {
            throw new IllegalArgumentException("Eager allocation budget must be nonnegative: " + bytes);
        }
        return bytes;
    }

    /** Mutable options builder; built options do not retain the builder. */
    public static final class Builder {
        private boolean preserveStringPadding;
        private long maxEagerAllocationBytes = Long.MAX_VALUE;

        private Builder() {
        }

        /** Sets whether trailing NUL bytes in S values are preserved. */
        public Builder preserveStringPadding(boolean preserveStringPadding) {
            this.preserveStringPadding = preserveStringPadding;
            return this;
        }

        /**
         * Sets the inclusive eager budget; {@link Long#MAX_VALUE} is unlimited.
         *
         * @throws IllegalArgumentException if the budget is negative
         */
        public Builder maxEagerAllocationBytes(long maxEagerAllocationBytes) {
            this.maxEagerAllocationBytes = checkedBudget(maxEagerAllocationBytes);
            return this;
        }

        /** Returns immutable options with the current settings. */
        public NpyReadOptions build() {
            return new NpyReadOptions(preserveStringPadding, maxEagerAllocationBytes);
        }
    }
}
