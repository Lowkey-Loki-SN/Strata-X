"""Check launcher argument forwarding without starting a model, systemd, or GPU checks.

Run: python tools/test_dsv41_launcher_args.py
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = (
    (ROOT / "launch-dsv4.1-flash-ud-q2kxl.sh", ROOT / "strata-dsv41-ud-q2kxl.json"),
    (ROOT / "launch-dsv4.1-flash.sh", ROOT / "strata-dsv41-native.json"),
)


def env_python():
    """The Python moex/env.sh picks for the launchers ($STRATA_PYTHON, else ./.venv, else a Strata install beside
    the checkout, else python3)."""
    return subprocess.run(["/bin/sh", "-c", f'cd "{ROOT}" && . moex/env.sh && printf %s "$STRATA_PYTHON"'],
                          text=True, capture_output=True, check=True).stdout


class LauncherArgsTest(unittest.TestCase):
    def run_launcher_slice(self, launcher, *args, extra_env=None):
        # Exercise the actual host/key guard and shell exec line, replacing only systemd-run with
        # an argument recorder. The fixed Python/model command is never run.
        lines = launcher.read_text().splitlines()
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

    def forwarded(self, launcher, *args, extra_env=None):
        result = self.run_launcher_slice(launcher, *args, extra_env=extra_env)
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        return json.loads(result.stdout)

    def test_default_command_unchanged(self):
        py = env_python()
        for launcher, cfg in LAUNCHERS:
            with self.subTest(launcher=launcher.name):
                self.assertEqual(self.forwarded(launcher), [
                    "--user", "--scope", "--quiet", "--collect", "--",
                    py,
                    str(ROOT / "serve/server.py"), "--engine", "strata", "--config",
                    str(cfg), "--port", "1234",
                ])

    def test_custom_host_and_key(self):
        args = ["--host", "0.0.0.0", "--api-key", "secret with spaces;$literal"]
        for launcher, _ in LAUNCHERS:
            with self.subTest(launcher=launcher.name):
                self.assertEqual(self.forwarded(launcher, *args), self.forwarded(launcher) + args)

    def test_non_loopback_requires_key(self):
        for launcher, _ in LAUNCHERS:
            with self.subTest(launcher=launcher.name):
                for bad in (["--host", "0.0.0.0"], ["--host=0.0.0.0"], ["--ho", "0.0.0.0"], ["--hos=0.0.0.0"]):
                    r = self.run_launcher_slice(launcher, *bad)
                    self.assertNotEqual(r.returncode, 0, msg=f"{bad} should be refused")
                    self.assertIn("refusing non-loopback", r.stderr)
                self.assertEqual(
                    self.forwarded(launcher, "--ho", "0.0.0.0", "--api-k", "abbr-secret"),
                    self.forwarded(launcher) + ["--ho", "0.0.0.0", "--api-k", "abbr-secret"],
                )
                self.assertEqual(
                    self.forwarded(launcher, "--host", "0.0.0.0", extra_env={"STRATA_API_KEY": "env-secret"}),
                    self.forwarded(launcher) + ["--host", "0.0.0.0"],
                )

    def test_equals_form_and_help(self):
        for launcher, _ in LAUNCHERS:
            for args in (["--host=127.0.0.1"], ["--help"]):
                with self.subTest(launcher=launcher.name, args=args):
                    self.assertEqual(self.forwarded(launcher, *args), self.forwarded(launcher) + args)


if __name__ == "__main__":
    unittest.main()
