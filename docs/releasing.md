# Manual Maven Central release

The current release candidate is `com.horako:javanpy:0.2.0`. Preparing or
verifying a candidate does not authorize signing, upload, publication, tags
or GitHub Releases. Each release action below requires maintainer authorization.

## Ordinary builds and PR CI

```sh
java -version
mvn -version
mvn -P'!central-release' clean verify
```

The ordinary build runs tests and attaches main, sources and Javadoc JARs:

```text
target/javanpy-0.2.0.jar
target/javanpy-0.2.0-sources.jar
target/javanpy-0.2.0-javadoc.jar
```

Doclint is active and Javadoc errors fail the build; missing-documentation
warnings do not. The `central-release` profile is inactive by default. Ordinary
builds are safe when it remains inactive: they do not invoke GPG or contact
publication endpoints, and need no signing keys, Sonatype tokens or publishing
credentials. Maven may download build plugins and dependencies.

External configuration can activate profiles, including `settings.xml`,
`.mvn/maven.config` and `MAVEN_ARGS`. Before release preparation, check effective
activation with `mvn help:active-profiles` using the same environment and arguments
as the intended build; stop if `central-release` is unexpectedly active. This
inspection goal does not execute signing. For ordinary verification, explicitly
deactivate it when needed:

```sh
mvn -P'!central-release' clean verify
```

If the profile is activated externally, release signing may run at `verify`,
even for an otherwise ordinary command. The current `skipUpload=true` prevents
Central upload even with the profile active; `autoPublish=false` alone does not
prevent upload. Do not override these safeguards.
Keep ordinary GitHub CI on Java 21 with `contents: read` and no release secrets.

The root `LICENSE` is copied without filtering to `META-INF/LICENSE` in the main
and sources JARs. It is staged as a Javadoc resource and included as
`resources/LICENSE` in the Javadoc JAR, alongside the generated third-party
`legal/` notices. No separate license text or invented NOTICE is maintained.

## Release preparation

1. Review and merge any configuration changes separately from the release version bump.
   The approved developer metadata is ID/name `horako` and public URL
   `https://github.com/horako`. Do not add a legal name, email or organization
   without separate approval. Verify effective profile activation as described
   above before preparing the candidate.
2. With explicit approval, prepare version `0.2.0` on `release/0.2.0` and record
   the reviewed release commit SHA once committed. Use a clean, isolated
   checkout of that commit for release builds; preserve unrelated local files.
   The namespace `com.horako` is verified.
3. Check `java -version` and `mvn -version`, then run
   `mvn -P'!central-release' clean verify` on
   **Java 21**, including CI for the exact release commit. A newer JDK using
   `--release 21` is supplementary evidence, not a substitute for Java 21 tests.
   Never install a JDK or change IDE/JDK settings automatically.
4. Inspect the main, sources and Javadoc JARs. Confirm Java 21 class-file major
   version 65, expected public API documentation, matching sources and test-only
   dependencies. Exclude test fixtures/classes, unrelated local files and secrets.
   Compare the embedded project license bytes in all three JARs with the root
   `LICENSE`; preserve generated third-party legal notices. Carry forward any
   applicable existing NOTICE content; do not invent a NOTICE file.

## Authorized signing and local bundle generation

Do not run the following command during unsigned candidate preparation. First
obtain approval to sign the selected release candidate and confirm the POM is `0.2.0`.
The Central Publishing Maven Plugin 0.12.0 requires **Maven 3.9.2 or newer**.
The existing Maven 3.9.10 environment satisfies this requirement; confirm the
actual version with `mvn -version`.
Use an existing approved GPG key, or obtain separate approval for manual key
creation. Its public key must be retrievable from a Central-supported keyserver.
Keep private key material outside the repository and use gpg-agent/pinentry for
the passphrase; never pass secrets as Maven command arguments or record them in
documentation, logs or chat. Back up the key and revocation material securely.

The following fingerprint argument is public, not a password; replace it with
the approved full signing fingerprint:

```sh
mvn -Pcentral-release clean deploy -Dgpg.keyname=FULL_PUBLIC_KEY_FINGERPRINT
```

This explicit profile signs at `verify`, then assembles the Central bundle at
`deploy` (and installs artifacts in the local Maven repository). It has no
automatic activation configured in the POM, but external activation still
applies as described above. Its configured settings are `autoPublish=false`,
`skipUpload=true` and `checksums=all`: **the command must not upload or publish**.
Do not override those safeguards. `skipPublishing` is not a bundle-only mode.
No Portal token or Maven publishing-server credentials are needed for this path.

Expected output:

```text
target/central-publishing/central-bundle.zip
```

Inspect the final ZIP, not just artifacts from an earlier build:

```sh
unzip -t target/central-publishing/central-bundle.zip
unzip -l target/central-publishing/central-bundle.zip
shasum -a 256 target/central-publishing/central-bundle.zip
```

Its root must contain Maven repository layout, without an extra wrapper:

```text
com/horako/javanpy/0.2.0/
    javanpy-0.2.0.jar
    javanpy-0.2.0-sources.jar
    javanpy-0.2.0-javadoc.jar
    javanpy-0.2.0.pom
```

Each of these four files needs a detached `.asc` signature and `.md5`/`.sha1`
checksums. The plugin also generates `.sha256`/`.sha512` checksums. Signatures
need no checksums, and checksum files need no signatures.

Extract the ZIP into a separate inspection directory. For each of the four files,
run `gpg --verify FILE.asc FILE`, confirm the approved fingerprint and verify its
checksums against its exact bytes. Review the staged POM for release coordinates,
complete metadata and correct scopes. Smoke-test a Java 21 consumer. Record the
commit SHA, JDK/Maven versions, signing fingerprint and ZIP SHA-256; retain this
exact bundle. Any rebuild requires renewed artifact inspection.

## Manual upload, validation and final publication

1. Obtain upload authorization, then sign into
   [Central Publisher Portal](https://central.sonatype.com/publishing/deployments)
   using the account authorized for `com.horako`. Select the inspected ZIP in
   the browser upload flow. The UI's initial **Publish Component** action uploads
   for validation; it is distinct from the final deployment **Publish** action.
   Browser upload does not require creating a publishing token.
2. Record the deployment ID and wait for successful Portal validation. Review
   coordinates and validation results. If validation fails, stop and fix the
   candidate; do not bypass requirements. An unpublished deployment can be
   dropped and replaced, with renewed inspection and approval.
3. **Stop for separate explicit maintainer approval before final Publish.**
   Approval must identify the deployment, release commit and bundle hash.
4. Only after that approval, press the deployment's **Publish** button. Wait for
   successful publication and verify availability and consumer resolution from
   Maven Central.
5. After confirmed publication, create tag `v0.2.0` explicitly at the recorded
   release commit (not a potentially newer `main`), then create the matching
   GitHub Release and release notes. Do not tag earlier in this workflow.

Published Central versions are immutable: they cannot normally be overwritten
or deleted. Fix published mistakes in a new version, such as `0.2.1`. Deleting a
GitHub Release or moving a tag cannot roll back Central. If publication succeeds
but tagging fails, complete the tag/Release step; do not republish the version.

## References

- [Central requirements](https://central.sonatype.org/publish/requirements/)
- [Official Maven plugin and bundle-only parameters](https://central.sonatype.org/publish/publish-portal-maven/)
- [Manual bundle upload](https://central.sonatype.org/publish/publish-portal-upload/)
- [Portal validation and publication](https://central.sonatype.org/publish/publish-portal-guide/)
- [GPG signing and supported keyservers](https://central.sonatype.org/publish/requirements/gpg/)
