"""Check launch-inkling2-small.sh argument forwarding and non-loopback API-key guard
without starting a model or systemd.

Run: python3 tools/test_inkling2_launcher_args.py
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "launch-inkling2-small.sh"
CFG = ROOT / "strata-inkling2-ud-q2kxl.json"


def env_python():
    """The Python moex/env.sh picks for the launchers ($STRATA_PYTHON, else ./.venv, else a Strata install beside
    the checkout, else python3)."""
    return subprocess.run(["/bin/sh", "-c", f'cd "{ROOT}" && . moex/env.sh && printf %s "$STRATA_PYTHON"'],
                          text=True, capture_output=True, check=True).stdout


class Inkling2LauncherArgsTest(unittest.TestCase):
    def run_launcher_slice(self, *args, extra_env=None):
        lines = LAUNCHER.read_text().splitlines()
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
            str(CFG), "--port", "1234",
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

    def test_later_port_wins(self):
        ap = argparse.ArgumentParser()
        ap.add_argument("--port", type=int, default=8095)
        ap.add_argument("--host", default=None)
        ap.add_argument("--api-key", default="")
        cmd = self.forwarded("--host", "172.17.0.1", "--api-key", "k", "--port", "8080")
        server_args = cmd[cmd.index("--port"):]
        a = ap.parse_args(server_args)
        self.assertEqual((a.port, a.host, a.api_key), (8080, "172.17.0.1", "k"))


if __name__ == "__main__":
    unittest.main()
