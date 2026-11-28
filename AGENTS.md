# Development guidelines

This file contains permanent project rules for AI coding agents.

## Project

javanpy is a Java library for reading NumPy `.npy` files.

- Java version: 21
- Build system: Maven
- Test framework: JUnit 5
- Base package: `com.horako.javanpy`

## Project structure

- `src/main/java/com/horako/javanpy/`: library source code
- `src/test/java/com/horako/javanpy/`: JUnit tests
- `docs/`: Documentation
- `tools`: Utility scripts and tools
- `pom.xml`: Maven build configuration
- `README.md`: project overview and build instructions
- `.github/workflows/`: continuous integration configuration

## Rules

- Prefer simple, maintainable implementations and follow standard Java conventions.
- Do not introduce new runtime dependencies without approval.
- Include appropriate tests for every feature and bug fix.
- When implementing or reviewing stream reads, preserve and propagate original
  `IOException` failures; never assume inherited `InputStream` bulk-read methods
  preserve exceptions after partial progress. Test streams that override only
  `read()`, including transient failures. Verify permanent reader invalidation
  where required by its contract and no additional stream reads after failure.
  Preserve exact payload boundaries and avoid hidden read-ahead.
- Run `mvn test` after code changes.
- Do not change public APIs without explicit approval.
- Stay within the scope of the current issue or task.
- Explain the implementation plan before making changes.
- Summarize changes and test results after completing a task.
- Do not commit, push, or create releases without explicit permission.
- Agents may modify source code, documentation, tests, and other project files when required by
  an approved task.
- Restrictions on which files may be modified apply only to the specific task
  for which they were given.

## IDE and JDK environment rules

The development environment is owned and configured by the maintainer.

- Never download or install a JDK without explicit maintainer approval.
- Never automatically change the IntelliJ IDEA Project SDK, module SDKs, Maven Runner JRE, or Maven Importer JDK.
- Never modify `.idea/`, `*.iml`, or user-specific IDE configuration without explicit approval.
- Before running Maven, inspect the existing Java environment using `java -version` and `mvn -version`.
- Prefer an already installed compatible JDK.
- Java 21 is the project's minimum supported runtime and compilation target.
- When a newer JDK is used with `--release 21`, clearly report the actual JDK version used for testing.
- Do not claim that testing with a newer JDK is equivalent to testing on Java 21.
- If Java 21 is unavailable locally, report this limitation and rely on the existing Java 21 GitHub Actions CI for compatibility verification.
- Do not modify environment settings merely to make IDE diagnostics pass.
- Ask for permission before making changes to developer-specific tooling or environment configuration.

Keep these rules concise and consistent with the existing AGENTS.md instructions.
