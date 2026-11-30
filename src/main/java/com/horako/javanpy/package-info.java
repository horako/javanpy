/**
 * javanpy reads NumPy NPY 1.0, 2.0 and 3.0 arrays on Java 21 or later.
 *
 * <p>{@link com.horako.javanpy.NpyReader} provides sequential scalar reads and
 * immutable eager arrays for numeric, boolean and fixed-width S/U dtypes.
 * Its structured factories support rank-one numeric/S/U records and columns;
 * {@link com.horako.javanpy.NpyFormat#readStructuredHeader(java.io.InputStream)}
 * inspects structured metadata at any rank. Object/pickle, nested structures
 * and subarrays are unsupported.</p>
 *
 * <p>Caller-provided streams are never closed, and no hidden buffering or
 * read-ahead is introduced. Path-based APIs own their streams. Eager loading
 * is unlimited by default; {@link com.horako.javanpy.NpyReadOptions} provides
 * an optional conservative allocation budget, not a heap guarantee.</p>
 */
package com.horako.javanpy;
