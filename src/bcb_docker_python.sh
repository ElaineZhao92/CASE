#!/usr/bin/env bash
# BCB evaluation wrapper: runs the given Python script inside the official
# BigCodeBench Docker image that has all 130+ required libraries pre-installed.
#
# Called by grader.py as: [this_script, "m.py"] with cwd=tempdir
# Maps cwd into /sandbox inside the container.
#
# Usage: BCB_PYTHON=/path/to/bcb_docker_python.sh  (set before calling eval_suite.py)
set -e
WORKDIR="$(realpath "$(pwd)")"
exec docker run --rm \
  --network none \
  -v "${WORKDIR}:/sandbox" \
  -w /sandbox \
  terryzho/bigcodebench-evaluate:latest \
  python "$@"
