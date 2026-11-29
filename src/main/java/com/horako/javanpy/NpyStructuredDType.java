package com.horako.javanpy;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Immutable numeric/string structured dtype metadata, including serialized padding.
 * Instances are produced by {@link NpyFormat#readStructuredHeader(java.io.InputStream)}.
 * No native alignment is inferred from field offsets.
 */
public final class NpyStructuredDType {
    private final String descriptor;
    private final List<NpyStructuredField> fields;
    private final Map<String, Integer> fieldIndices;
    private final long itemWidthBytes;

    NpyStructuredDType(String descriptor, List<NpyStructuredField> fields, long itemWidthBytes) {
        this.descriptor = Objects.requireNonNull(descriptor, "descriptor");
        this.fields = List.copyOf(fields);
        if (fields.isEmpty()) {
            throw new IllegalArgumentException("Structured dtypes require at least one named supported field");
        }
        if (itemWidthBytes < 0) {
            throw new IllegalArgumentException("Structured record size must be nonnegative");
        }
        Map<String, Integer> byName = new HashMap<>();
        long end = 0;
        for (NpyStructuredField field : this.fields) {
            if (byName.putIfAbsent(field.name(), byName.size()) != null) {
                throw new IllegalArgumentException("Duplicate structured field name: " + field.name());
            }
            if (field.offsetBytes() < end) {
                throw new IllegalArgumentException("Overlapping or out-of-order structured fields are not supported");
            }
            end = Math.addExact(field.offsetBytes(), field.dtype().itemWidthBytes());
            if (end > itemWidthBytes) {
                throw new IllegalArgumentException("Structured field extends beyond the record size: " + field.name());
            }
        }
        this.fieldIndices = Map.copyOf(byName);
        this.itemWidthBytes = itemWidthBytes;
    }

    /** Returns the original descriptor expression, including padding entries and escapes. */
    public String descriptor() {
        return descriptor;
    }

    /** Returns named fields in declaration order, excluding padding. */
    public List<NpyStructuredField> fields() {
        return fields;
    }

    /**
     * Finds a field by its exact decoded name, without normalization.
     *
     * @throws NullPointerException if name is null
     * @throws IllegalArgumentException if no field has that name
     */
    public NpyStructuredField field(String name) {
        return fields.get(fieldIndex(name));
    }

    int fieldIndex(String name) {
        Objects.requireNonNull(name, "name");
        Integer index = fieldIndices.get(name);
        if (index == null) {
            throw new IllegalArgumentException("Unknown structured field: " + name);
        }
        return index;
    }

    /** Returns the complete record size, including leading, inter-field and trailing padding. */
    public long itemWidthBytes() {
        return itemWidthBytes;
    }
}
