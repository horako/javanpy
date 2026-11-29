"""Check structured fixture completeness and reproducibility without writing files."""

import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import generate_npy_fixtures as generator


class StructuredFixtureGenerationTest(unittest.TestCase):
    def test_default_and_structured_only_reproduce_all_structured_fixtures(self):
        expected = {
            path.name: path.read_bytes()
            for path in generator.STRUCTURED_FIXTURE_DIR.glob("*.npy")
        }
        self.assertEqual(18, len(expected))

        for arguments in ([], ["--structured-only"]):
            with self.subTest(arguments=arguments):
                generated = {}

                def capture_fixture(name, array, version,
                                    directory=generator.FIXTURE_DIR, allow_pickle=False):
                    if directory == generator.STRUCTURED_FIXTURE_DIR:
                        self.assertNotIn(name, generated)
                        stream = io.BytesIO()
                        generator.write_array(stream, array, version=version,
                                              allow_pickle=allow_pickle)
                        generated[name] = stream.getvalue()

                with patch.object(sys, "argv", ["generate_npy_fixtures.py", *arguments]), \
                        patch.object(Path, "mkdir"), \
                        patch.object(generator, "save_fixture", side_effect=capture_fixture), \
                        contextlib.redirect_stdout(io.StringIO()):
                    generator.main()

                self.assertEqual(expected.keys(), generated.keys())
                for name, contents in expected.items():
                    self.assertEqual(contents, generated[name], name)


if __name__ == "__main__":
    unittest.main()
