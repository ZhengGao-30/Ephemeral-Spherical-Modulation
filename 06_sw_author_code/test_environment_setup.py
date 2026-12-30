"""Local-only guards for the SW venv inheritance and package-resolution repair."""
import json
import os
from pathlib import Path
import re
import sys
import sysconfig
import tempfile
import types
import unittest
from unittest.mock import patch

import environment_setup as setup
import common


class IsolatedEnvironmentTests(unittest.TestCase):
    def fixture(self, directory):
        root = Path(directory)
        base = root / 'common'
        base_site = base / 'lib' / 'python3.11' / 'site-packages'
        overlay = root / 'sw-author-test'
        overlay_site = overlay / 'lib' / 'python3.11' / 'site-packages'
        base_site.mkdir(parents=True)
        overlay_site.mkdir(parents=True)
        site_file = root / 'base-site.txt'
        site_file.write_text(str(base_site) + '\n', encoding='utf-8')
        return base, base_site, overlay, overlay_site, site_file

    def test_old_venv_misinheritance_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base, base_site, overlay, overlay_site, site_file = self.fixture(directory)
            with patch.object(setup, 'BASE_PREFIX', base), patch.object(setup, 'SW_PREFIX_ROOT', Path(directory)), patch.object(sys, 'prefix', str(overlay)), \
                 patch.object(sys, 'base_prefix', str(Path(directory))), \
                 patch.object(setup.sysconfig, 'get_paths', return_value={'purelib': str(overlay_site)}), \
                 patch.object(sys, 'path', [str(overlay_site)]):
                with self.assertRaises(FileNotFoundError):
                    setup.verify(overlay, site_file)
                setup.link_base(overlay, site_file)
                with self.assertRaisesRegex(ValueError, 'both isolated and common'):
                    setup.verify(overlay, site_file)

    def test_only_common_torch_with_overlay_precedence_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            base, base_site, overlay, overlay_site, site_file = self.fixture(directory)
            torch_file = base_site / 'torch' / '__init__.py'
            torch_file.parent.mkdir()
            torch_file.write_text('', encoding='utf-8')
            fake_torch = types.SimpleNamespace(__file__=str(torch_file), __version__='2.5.1+cu124',
                                               version=types.SimpleNamespace(cuda='12.4'))
            with patch.object(setup, 'BASE_PREFIX', base), patch.object(setup, 'SW_PREFIX_ROOT', Path(directory)), patch.object(sys, 'prefix', str(overlay)), \
                 patch.object(sys, 'base_prefix', str(Path(directory))), \
                 patch.object(setup.sysconfig, 'get_paths', return_value={'purelib': str(overlay_site)}), \
                 patch.dict(sys.modules, {'torch': fake_torch}), \
                 patch.object(setup.metadata, 'version', return_value='2.5.1+cu124'), \
                 patch.object(setup.metadata, 'distribution', return_value=types.SimpleNamespace(version='2.5.1+cu124', locate_file=lambda _: base_site)):
                setup.link_base(overlay, site_file)
                with patch.object(sys, 'path', [str(overlay_site), str(base_site)]):
                    self.assertEqual(setup.verify(overlay, site_file)['torch_origin'], str(torch_file))
                with patch.object(sys, 'path', [str(base_site), str(overlay_site)]):
                    with self.assertRaisesRegex(ValueError, 'take precedence'):
                        setup.verify(overlay, site_file)
                (overlay_site / 'torch').mkdir()
                with patch.object(sys, 'path', [str(overlay_site), str(base_site)]):
                    with self.assertRaisesRegex(ValueError, 'second Torch'):
                        setup.verify(overlay, site_file)

    def test_real_off_site_declared_module_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base, base_site, overlay, overlay_site, site_file = self.fixture(directory)
            wrong = Path(directory) / 'unrelated-imports'
            fake = wrong / 'diffusers'
            fake.mkdir(parents=True)
            (fake / '__init__.py').write_text('version = "fake off-site import"\n', encoding='utf-8')
            torch_file = base_site / 'torch' / '__init__.py'
            torch_file.parent.mkdir()
            torch_file.write_text('', encoding='utf-8')
            fake_torch = types.SimpleNamespace(__file__=str(torch_file), __version__='2.5.1+cu124',
                                               version=types.SimpleNamespace(cuda='12.4'))
            origins = {'torch': base_site, 'diffusers': overlay_site}
            versions = {'torch': '2.5.1+cu124', 'diffusers': '0.21.4'}
            def distribution(name):
                return types.SimpleNamespace(version=versions[name], locate_file=lambda _, site=origins[name]: site)
            saved = sys.modules.pop('diffusers', None)
            try:
                with patch.object(setup, 'BASE_PREFIX', base), patch.object(setup, 'SW_PREFIX_ROOT', Path(directory)), \
                     patch.object(sys, 'prefix', str(overlay)), patch.object(sys, 'base_prefix', str(Path(directory))), \
                     patch.object(setup.sysconfig, 'get_paths', return_value={'purelib': str(overlay_site)}), \
                     patch.object(common, 'AUTHOR_PINS', {'diffusers': '0.21.4'}), \
                     patch.object(setup, 'EXTRA_PINS', {'torch': '2.5.1+cu124'}), \
                     patch.dict(sys.modules, {'torch': fake_torch}), \
                     patch.object(setup.metadata, 'version', side_effect=lambda name: versions[name]), \
                     patch.object(setup.metadata, 'distribution', side_effect=distribution), \
                     patch.object(sys, 'path', [str(wrong), str(overlay_site), str(base_site), *sys.path]):
                    setup.link_base(overlay, site_file)
                    with self.assertRaisesRegex(ValueError, 'mismatched or unapproved origins'):
                        setup.verify(overlay, site_file, installed=True)
                    self.assertEqual(Path(sys.modules['diffusers'].__file__).resolve(), fake / '__init__.py')
            finally:
                sys.modules.pop('diffusers', None)
                if saved is not None:
                    sys.modules['diffusers'] = saved

    def test_module_metadata_site_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            base, base_site, overlay, overlay_site, site_file = self.fixture(directory)
            torch_file = base_site / 'torch' / '__init__.py'
            diffusers_file = overlay_site / 'diffusers' / '__init__.py'
            torch_file.parent.mkdir()
            diffusers_file.parent.mkdir()
            torch_file.write_text('', encoding='utf-8')
            diffusers_file.write_text('', encoding='utf-8')
            fake_torch = types.SimpleNamespace(__file__=str(torch_file), __version__='2.5.1+cu124',
                                               version=types.SimpleNamespace(cuda='12.4'))
            fake_diffusers = types.SimpleNamespace(__file__=str(diffusers_file))
            versions = {'torch': '2.5.1+cu124', 'diffusers': '0.21.4'}
            def distribution(name):
                return types.SimpleNamespace(version=versions[name], locate_file=lambda _: base_site)
            with patch.object(setup, 'BASE_PREFIX', base), patch.object(setup, 'SW_PREFIX_ROOT', Path(directory)), \
                 patch.object(sys, 'prefix', str(overlay)), patch.object(sys, 'base_prefix', str(Path(directory))), \
                 patch.object(setup.sysconfig, 'get_paths', return_value={'purelib': str(overlay_site)}), \
                 patch.object(common, 'AUTHOR_PINS', {'diffusers': '0.21.4'}), \
                 patch.object(setup, 'EXTRA_PINS', {'torch': '2.5.1+cu124'}), \
                 patch.dict(sys.modules, {'torch': fake_torch, 'diffusers': fake_diffusers}), \
                 patch.object(setup.metadata, 'version', side_effect=lambda name: versions[name]), \
                 patch.object(setup.metadata, 'distribution', side_effect=distribution), \
                 patch.object(sys, 'path', [str(overlay_site), str(base_site)]):
                setup.link_base(overlay, site_file)
                with self.assertRaisesRegex(ValueError, 'mismatched or unapproved origins'):
                    setup.verify(overlay, site_file, installed=True)

    def test_pip_report_only_contains_declared_pins(self):
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / 'pip.json'
            def write(name, version):
                report.write_text(json.dumps({'install': [{'metadata': {'name': name, 'version': version}}]}),
                                  encoding='utf-8')
            write('diffusers', '0.21.4')
            self.assertEqual(setup.verify_pip_report(report)['installed_packages']['diffusers'], '0.21.4')
            write('torch', '2.12.0')
            with self.assertRaisesRegex(ValueError, 'unexpected package'):
                setup.verify_pip_report(report)
            write('nvidia-cublas-cu13', '13.0')
            with self.assertRaisesRegex(ValueError, 'unexpected package'):
                setup.verify_pip_report(report)

    def test_setup_cannot_resolve_transitive_torch(self):
        script = (Path(__file__).parent / 'prepare_environment.sh').read_text(encoding='utf-8')
        pbs = (Path(__file__).parent / 'katana_author.pbs').read_text(encoding='utf-8')
        self.assertIn('pip install --no-deps --no-cache-dir --only-binary=:all:', script)
        self.assertNotIn('venv --system-site-packages', script)
        self.assertLess(script.index('unset PYTHONPATH PYTHONHOME'), script.index('"$BASE" -B -c'))
        self.assertIn('unset PYTHONHOME', pbs)
        self.assertIn('export PYTHONPATH="$SOURCE"', pbs)
        self.assertLess(script.index('s.f_favail>=10000'), script.index('mkdir -p "$ROOT/environment'))
        self.assertLess(script.index('environment_setup.py --prefix'), script.index('pip install --no-deps'))

    def test_shell_guards_reject_invalid_runtime_even_when_python_is_optimized(self):
        root = Path(__file__).parent
        script = (root / 'prepare_environment.sh').read_text(encoding='utf-8')
        pbs = (root / 'katana_author.pbs').read_text(encoding='utf-8')
        self.assertIn('unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE', script)
        self.assertIn('unset PYTHONHOME PYTHONOPTIMIZE', pbs)
        setup_codes = [re.search(r"-c '([^']+)'", line).group(1)
                       for line in script.splitlines() if " -B -c '" in line]
        job_codes = [re.search(r"-c '([^']+)'", line).group(1)
                     for line in pbs.splitlines() if " -B -c '" in line]
        self.assertEqual((len(setup_codes), len(job_codes)), (3, 2))
        self.assertEqual(job_codes, [setup_codes[0], setup_codes[0]])
        for code in setup_codes + job_codes:
            self.assertNotIn('assert ', code)

        wrong_common = types.SimpleNamespace(source_digest=lambda: '1' * 64)
        wrong_torch = types.SimpleNamespace(__file__='/invalid/torch/__init__.py',
                                            __version__='wrong', version=types.SimpleNamespace(cuda='wrong'))
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(sys.modules, {'common': wrong_common, 'torch': wrong_torch}), \
                 patch.dict(os.environ, {'SW_BUNDLE_DIGEST': '0' * 64}), \
                 patch.object(os, 'statvfs', return_value=types.SimpleNamespace(f_favail=0), create=True), \
                 patch.object(sysconfig, 'get_paths', return_value={'purelib': directory}):
                for code in setup_codes + job_codes:
                    with self.subTest(code=code):
                        with self.assertRaises(SystemExit) as caught:
                            exec(compile(code, '<exact-sw-shell-guard>', 'exec', optimize=1), {})
                        self.assertNotEqual(caught.exception.code, 0)

            # The successful Torch check must still emit the base-site path
            # consumed by the isolated overlay setup.
            good_torch = types.SimpleNamespace(__file__=str(Path(directory) / 'torch' / '__init__.py'),
                                               __version__='2.5.1+cu124',
                                               version=types.SimpleNamespace(cuda='12.4'))
            with patch.dict(sys.modules, {'torch': good_torch}), \
                 patch.object(sysconfig, 'get_paths', return_value={'purelib': directory}):
                from contextlib import redirect_stdout
                from io import StringIO
                output = StringIO()
                with redirect_stdout(output):
                    exec(compile(setup_codes[2], '<exact-sw-shell-guard>', 'exec', optimize=1), {})
                self.assertEqual(output.getvalue().strip(), str(Path(directory).resolve()))


if __name__ == '__main__':
    unittest.main()
