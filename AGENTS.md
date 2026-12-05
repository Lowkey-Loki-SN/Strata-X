# AGENTS.md

Strata runs the Qwen3.8-Flash-Next mixture-of-experts model (and its Coder, Swift 1.5 and Unsloth variants) on a
normal PC: one NVIDIA or AMD graphics card plus system RAM, on Windows or Linux. It has a C++/CUDA/HIP engine
(`src/`, `include/`), a Python server with an OpenAI- and Anthropic-compatible API and a web app (`serve/`), and a
one-click installer (`setup.py`, started by `START-HERE.bat` / `setup.sh`).

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**: check the PC, pick the model by RAM, run setup non-interactively,
start and verify the server, and connect the user's apps. Never expose the server beyond `127.0.0.1` without
`--api-key`. As an alternative to shell commands, Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md))
offers the same steps as tools.

## Working on the code

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md).
- Setup's own tests run without a GPU or downloads: `python tools/test_setup_<name>.py` (for example
  `tools/test_setup_amd.py`, `tools/test_setup_choices.py`).
- Keep the docs' style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.

## Strata-X (this fork)

- Start at [moex/README.md](moex/README.md): the fork's engine `strata-x` (GLM-5.3, DeepSeek-V4 / V4.1, MiMo-V2.6,
  Hy4, ERNIE-5.5), its build, the run-config templates in `moex/configs/` and the engineering notes in `moex/docs/`.
- Source `moex/env.sh` from the checkout's folder before running anything of the fork's: it keeps the fork's settings
  apart from an installed Strata, and sets the paths every script reads (`STRATA_X_DATA`, `STRATA_MODELS`, ...).
- Run configs (`strata-*.json`) and `run-*.sh` are per machine and never committed; change the templates instead.
- Before saying a model runs from a given download, check [moex/docs/QUANTS.md](moex/docs/QUANTS.md).

## Contributing a change or report

- Search the open issues and pull requests first, and add to a thread that already covers your point.
- Open an issue with the form that fits (bug report, feature request or question).
- One change per pull request. Say what it changes and what it leaves alone.
- Review your change yourself before you commit it, and again after every fix it needs: for gaps (the callers, code
  paths, model families, backends, config templates, tests and docs it should cover), loopholes (ways a guard or fix can
  be bypassed), regressions (defaults, outputs, speed, memory, and compatibility: the API, options, environment
  switches, run-config keys, log lines that tools read), side effects on code other model families or backends run, and
  personal data (the next point). Fix each finding, say with evidence why it is not a defect, or, when it lies outside
  your change, say so and where it is tracked (an issue, or the notes' backlog). Say in the pull request what you found
  and how you answered it.
- Keep personal data out of the change, its commit message, the pull-request text and whatever its code writes into
  files or logs people share: paths that name a user or a machine (a home folder's real path, scratch, temp and mount
  folders; the notes' `~/AI/...` is fine), user, host and real names and emails other than the identity you publish
  under, IP addresses other than 127.0.0.1 and 0.0.0.0, API keys and other secrets, prompts and answers from real use,
  and time stamps with a local time-zone offset in logs and files. Report a finding of it by its kind, not the data
  itself. Git's commit dates carry your own offset: commit with `TZ=UTC` if you would rather not publish it (commits
  already made keep theirs unless reset: `TZ=UTC git commit --amend --reset-author`, `TZ=UTC git rebase
  --reset-author-date`).
- Code, templates, text or data taken from another project or a model release (copied, adapted, ported, or translated
  into another language - an implementation that follows another project's code step by step counts): check that its
  license allows it (no license means no permission), add its copyright notice and license to
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) in the same change (a long license text goes in `LICENSES/`), meet
  the license's other terms (Apache-2.0 and licenses derived from it: mark the files you changed), and say at the code
  where it came from. Code written from a description of an algorithm is your own; credit an idea taken from another
  project in a comment.
- A new feature is opt-in, and the default path stays byte-identical to the last release. Say how you checked.
- Build every backend a file touches (CUDA, HIP, SYCL) before asking for review.
- Change a default only where you measured it faster, and show the numbers with what they were measured on.
- A report from hardware the maintainers do not have is welcome. Follow
  [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md), compare against a same-day run of the build you are
  testing, and say what you did not test.
- Open test requests and the hardware that is wanted are listed in [docs/TEST_REQUESTS.md](docs/TEST_REQUESTS.md).
