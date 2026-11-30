package com.horako.javanpy;

import java.util.List;
import java.util.Objects;

/**
 * Immutable metadata declared by a structured NPY header.
 * Shape metadata supports any rank without validating element-count or payload-size products.
 * For rank-one structured payloads, use {@link NpyReader#openStructured(java.io.InputStream)}
 * or {@link NpyReader#readStructured(java.io.InputStream)}.
 */
public final class NpyStructuredHeader {
    private final NpyStructuredDType dtype;
    private final boolean fortranOrder;
    private final List<Long> shape;

    NpyStructuredHeader(NpyStructuredDType dtype, boolean fortranOrder, List<Long> shape) {
        this.dtype = Objects.requireNonNull(dtype, "dtype");
        this.shape = List.copyOf(shape);
        for (long dimension : this.shape) {
            if (dimension < 0) {
                throw new IllegalArgumentException("Shape dimensions must be nonnegative");
            }
        }
        this.fortranOrder = fortranOrder;
    }

    /** Returns the original structured descriptor expression, not a scalar descriptor string. */
    public String descr() {
        return dtype.descriptor();
    }

    /** Returns the validated structured record layout. */
    public NpyStructuredDType dtype() {
        return dtype;
    }

    /** Returns whether the declared array is stored in Fortran order. */
    public boolean fortranOrder() {
        return fortranOrder;
    }

    /** Returns immutable dimensions; an empty list denotes a scalar. */
    public List<Long> shape() {
        return shape;
    }
}
