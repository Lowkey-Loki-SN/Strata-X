"""Check launch-mistral5-nano.sh's and launch-mistral5-flash.sh's argument forwarding and non-loopback API-key guard
without starting a model or systemd.

Run: python3 tools/test_mistral5_launcher_args.py
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def env_python():
    return subprocess.run(
        ["/bin/sh", "-c", f'cd "{ROOT}" && . moex/env.sh && printf %s "$STRATA_PYTHON"'],
        text=True, capture_output=True, check=True,
    ).stdout


class LauncherChecks:
    LAUNCHER = CFG = None   # each launcher's test below names its own

    def run_launcher_slice(self, *args, extra_env=None):
        lines = self.LAUNCHER.read_text().splitlines()
        exec_lines = [line for line in lines if line.startswith("exec systemd-run ")]
        self.assertEqual(len(exec_lines), 1)
        config_lines = [line for line in lines if line.startswith("cfg=")]
        self.assertEqual(len(config_lines), 1)
        me_lines = [line for line in lines if line.startswith("me=")]
        self.assertEqual(len(me_lines), 1)
        guard_start = next(i for i, l in enumerate(lines) if l.startswith("bind_host="))
        guard_end = next(i for i in range(guard_start, len(lines)) if lines[i].startswith("if pgrep "))
        guard_block = "\n".join(lines[guard_start:guard_end])
        with tempfile.TemporaryDirectory() as directory:
            recorder = Path(directory) / "systemd-run"
            recorder.write_text(
                "#!/usr/bin/env python3\n"
                "import json, sys\n"
                "print(json.dumps(sys.argv[1:]))\n"
            )
            recorder.chmod(0o755)
            env = {k: v for k, v in os.environ.items() if k != "STRATA_API_KEY"}
            env["PATH"] = directory + os.pathsep + env["PATH"]
            if extra_env:
                env.update(extra_env)
            script = f'cd "{ROOT}" && . moex/env.sh\n{config_lines[0]}\n{me_lines[0]}\n{guard_block}\n{exec_lines[0]}'
            return subprocess.run(
                ["/bin/sh", "-c", script, "launcher", *args],
                env=env, text=True, capture_output=True,
            )

    def forwarded(self, *args, extra_env=None):
        result = self.run_launcher_slice(*args, extra_env=extra_env)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return json.loads(result.stdout)

    def test_default_command_unchanged(self):
        self.assertEqual(self.forwarded(), [
            "--user", "--scope", "--quiet", "--collect", "--",
            env_python(),
            str(ROOT / "serve/server.py"), "--engine", "strata", "--config",
            str(self.CFG), "--port", "1234",
        ])

    def test_custom_host_and_key(self):
        args = ["--host", "0.0.0.0", "--api-key", "secret with spaces;$literal"]
        self.assertEqual(self.forwarded(*args), self.forwarded() + args)

    def test_non_loopback_requires_key(self):
        for bad in (["--host", "0.0.0.0"], ["--host=0.0.0.0"], ["--ho", "0.0.0.0"], ["--hos=0.0.0.0"]):
            r = self.run_launcher_slice(*bad)
            self.assertNotEqual(r.returncode, 0, msg=f"{bad} should be refused")
            self.assertIn("refusing non-loopback", r.stderr)
        self.assertEqual(
            self.forwarded("--ho", "0.0.0.0", "--api-k", "abbr-secret"),
            self.forwarded() + ["--ho", "0.0.0.0", "--api-k", "abbr-secret"],
        )
        self.assertEqual(
            self.forwarded("--host", "0.0.0.0", extra_env={"STRATA_API_KEY": "env-secret"}),
            self.forwarded() + ["--host", "0.0.0.0"],
        )

    def test_equals_form_and_help(self):
        for args in (["--host=127.0.0.1"], ["--help"], ["--port", "8080"]):
            with self.subTest(args=args):
                self.assertEqual(self.forwarded(*args), self.forwarded() + args)

    def test_template_json_valid(self):
        tpl = ROOT / "moex/configs" / self.CFG.name
        cfg = json.loads(tpl.read_text(encoding="utf-8"))
        self.assertEqual(cfg["family"], "mistral5")
        self.assertIn("-m", cfg["args"])
        self.assertIn("--spec", cfg["args"])
        self.assertTrue(cfg["vision"]["gpu"])


class NanoLauncherArgsTest(LauncherChecks, unittest.TestCase):
    LAUNCHER = ROOT / "launch-mistral5-nano.sh"
    CFG = ROOT / "strata-mistral5-nano-mxfp4.json"


class FlashLauncherArgsTest(LauncherChecks, unittest.TestCase):
    LAUNCHER = ROOT / "launch-mistral5-flash.sh"
    CFG = ROOT / "strata-mistral5-flash-mxfp4.json"


if __name__ == "__main__":
    unittest.main()
