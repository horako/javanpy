package com.horako.javanpy;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.tools.ToolProvider;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class NpyReadOptionsTest {
    @Test
    void legacyConstructorAndDefaultHaveUnlimitedBudgets() {
        assertFalse(NpyReadOptions.DEFAULT.preserveStringPadding());
        assertEquals(Long.MAX_VALUE, NpyReadOptions.DEFAULT.maxEagerAllocationBytes());
        for (boolean preserve : new boolean[]{false, true}) {
            NpyReadOptions options = new NpyReadOptions(preserve);
            assertEquals(preserve, options.preserveStringPadding());
            assertEquals(Long.MAX_VALUE, options.maxEagerAllocationBytes());
            assertEquals(new NpyReadOptions(preserve, Long.MAX_VALUE), options);
        }
        assertEquals(new NpyReadOptions(false), NpyReadOptions.DEFAULT);
    }

    @Test
    void builderDefaultsAndConfigurationMatchConstructors() {
        assertEquals(NpyReadOptions.DEFAULT, NpyReadOptions.builder().build());
        for (long budget : new long[]{0, 1, 512L * 1024 * 1024, Long.MAX_VALUE - 1, Long.MAX_VALUE}) {
            for (boolean preserve : new boolean[]{false, true}) {
                NpyReadOptions built = NpyReadOptions.builder()
                        .preserveStringPadding(preserve)
                        .maxEagerAllocationBytes(budget)
                        .build();
                assertEquals(new NpyReadOptions(preserve, budget), built);
                assertEquals(budget, built.maxEagerAllocationBytes());
            }
        }
    }

    @Test
    void negativeBudgetsAreRejectedWithoutMutatingTheBuilder() {
        NpyReadOptions.Builder builder = NpyReadOptions.builder().maxEagerAllocationBytes(42);
        for (long budget : new long[]{-1, -42, Long.MIN_VALUE}) {
            assertThrows(IllegalArgumentException.class, () -> new NpyReadOptions(false, budget));
            assertThrows(IllegalArgumentException.class, () -> builder.maxEagerAllocationBytes(budget));
            assertEquals(42, builder.build().maxEagerAllocationBytes());
        }
    }

    @Test
    void equalityIncludesBothSettingsAndBuiltOptionsAreIndependent() {
        NpyReadOptions.Builder builder = NpyReadOptions.builder();
        NpyReadOptions original = builder.build();
        NpyReadOptions configured = builder.preserveStringPadding(true).maxEagerAllocationBytes(42).build();
        builder.preserveStringPadding(false).maxEagerAllocationBytes(0);
        assertEquals(NpyReadOptions.DEFAULT, original);
        assertEquals(new NpyReadOptions(true, 42), configured);
        assertEquals(new NpyReadOptions(true, 42).hashCode(), configured.hashCode());
        assertNotEquals(new NpyReadOptions(false, 42), configured);
        assertNotEquals(new NpyReadOptions(true, 43), configured);
        assertTrue(NpyReadOptions.class.isRecord());
    }

    @Test
    void callerCompiledAgainstTheOriginalRecordLinksToTheExtendedRecord(@TempDir Path temp) throws Exception {
        Path sources = Files.createDirectories(temp.resolve("sources/com/horako/javanpy"));
        Path original = sources.resolve("NpyReadOptions.java");
        Files.writeString(original, """
                package com.horako.javanpy;
                public record NpyReadOptions(boolean preserveStringPadding) {
                    public static final NpyReadOptions DEFAULT = new NpyReadOptions(false);
                }
                """);
        Path caller = temp.resolve("LegacyOptionsCaller.java");
        Files.writeString(caller, """
                import com.horako.javanpy.NpyReadOptions;
                import java.util.function.Function;
                public class LegacyOptionsCaller {
                    public static NpyReadOptions create() {
                        return new NpyReadOptions(true);
                    }
                    public static NpyReadOptions createWithReference(boolean preserve) {
                        Function<Boolean, NpyReadOptions> constructor = NpyReadOptions::new;
                        return constructor.apply(preserve);
                    }
                    public static boolean pattern(NpyReadOptions options) {
                        return switch (options) {
                            case NpyReadOptions(boolean preserve) -> preserve;
                        };
                    }
                    public static boolean defaults() {
                        Record options = NpyReadOptions.DEFAULT;
                        return options.equals(new NpyReadOptions(false))
                            && !NpyReadOptions.DEFAULT.preserveStringPadding();
                    }
                }
                """);
        Path classes = Files.createDirectories(temp.resolve("classes"));
        var compiler = ToolProvider.getSystemJavaCompiler();
        assertNotNull(compiler, "Binary compatibility test requires a JDK");
        assertEquals(0, compiler.run(null, null, null, "--release", "21", "-d", classes.toString(),
                original.toString(), caller.toString()));

        try (URLClassLoader loader = new URLClassLoader(new URL[]{classes.toUri().toURL()},
                NpyReadOptions.class.getClassLoader())) {
            Class<?> legacy = loader.loadClass("LegacyOptionsCaller");
            Object options = legacy.getMethod("create").invoke(null);
            assertSame(NpyReadOptions.class, options.getClass());
            assertEquals(new NpyReadOptions(true, Long.MAX_VALUE), options);
            assertEquals(Boolean.TRUE, legacy.getMethod("defaults").invoke(null));
            for (boolean preserve : new boolean[]{false, true}) {
                Object referenced = legacy.getMethod("createWithReference", boolean.class).invoke(null, preserve);
                assertSame(NpyReadOptions.class, referenced.getClass());
                assertEquals(new NpyReadOptions(preserve, Long.MAX_VALUE), referenced);
                assertEquals(preserve, legacy.getMethod("pattern", NpyReadOptions.class)
                        .invoke(null, new NpyReadOptions(preserve, 42)));
            }
        }
    }
}
