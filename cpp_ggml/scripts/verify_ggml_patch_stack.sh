#!/usr/bin/env bash
# verify_ggml_patch_stack.sh
#
# Authoritative iron-rule-#1 check for the ggml patch stack (AGENTS.md §0-1:
# "the worktree's dirty diff matches the patch set exactly").
#
# Why not the literal `git apply --check --reverse ../ggml-patches/*.patch`
# on the live worktree: that check is ORDER-FRAGILE. A later patch that edits
# lines an earlier patch added (or a file an earlier patch created) breaks
# the earlier patch's reverse context, so the ascending --check reports false
# failures even though the stack is fine — and, worse, apply_ggml_patches.sh
# then classifies the WHOLE earlier patch as "superseded" and skips it on a
# fresh worktree, silently dropping its NEW FILES (0010 did exactly that:
# 0003 had been regenerated as a superset of 0010's .h/.cu hunks, so 0010 was
# skipped and submconv_tc.cu/.cuh never appeared; fixed 2026-11-25).
#
# This script runs the two checks that are conclusive:
#   1. REPLAY  — export HEAD, run apply_ggml_patches.sh's per-patch logic in
#                ascending order, require the result to be byte-identical to
#                the live worktree (diff -rq). Any SKIPPED patch fails.
#   2. REVERSE — reverse-apply the stack in DESCENDING order on the replay
#                and require it to equal a pristine HEAD export.
# The export has no .git, so the replay uses plain `git apply` where the real
# script uses `--3way`; a patch that needs the 3-way fallback shows up here
# as SKIPPED (conservative: fix the patch instead of relying on the fallback).
#
# Usage:  bash scripts/verify_ggml_patch_stack.sh
# Exit:   0 = the stack reproduces the worktree exactly and reverses cleanly.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GGML_DIR="${PROJECT_ROOT}/third_party/ggml"
PATCH_DIR="${PROJECT_ROOT}/third_party/ggml-patches"

if [[ ! -d "${GGML_DIR}/.git" && ! -f "${GGML_DIR}/.git" ]]; then
    echo "error: ggml submodule not found at ${GGML_DIR}" >&2
    exit 1
fi

WORK="$(mktemp -d /tmp/ggml-patch-stack.XXXXXX)"
trap 'rm -rf "${WORK}"' EXIT
PRISTINE="${WORK}/pristine"
REPLAY="${WORK}/replay"
mkdir -p "${PRISTINE}" "${REPLAY}"
git -C "${GGML_DIR}" archive HEAD | tar -x -C "${PRISTINE}"
cp -a "${PRISTINE}/." "${REPLAY}/"

shopt -s nullglob
PATCHES=("${PATCH_DIR}"/*.patch)
shopt -u nullglob
fail=0

echo "== replay: HEAD + ${#PATCHES[@]} patches (ascending, apply_ggml_patches.sh logic) =="
for PATCH in "${PATCHES[@]}"; do
    NAME="$(basename "${PATCH}")"
    if git -C "${REPLAY}" apply --check --reverse "${PATCH}" >/dev/null 2>&1; then
        echo "  already-applied on a clean export (unexpected): ${NAME}"
        fail=1
    elif git -C "${REPLAY}" apply --check "${PATCH}" >/dev/null 2>&1; then
        if git -C "${REPLAY}" apply --whitespace=nowarn "${PATCH}"; then
            echo "  applied: ${NAME}"
        else
            echo "  APPLY FAILED: ${NAME}"
            fail=1
        fi
    else
        echo "  SKIPPED (fwd+rev checks fail): ${NAME}"
        echo "    -> on a fresh worktree this patch's content is NEVER created"
        fail=1
    fi
done

echo "== replay vs live worktree =="
if diff -rq -x .git "${REPLAY}" "${GGML_DIR}" > "${WORK}/diff.txt"; then
    echo "  byte-identical"
else
    echo "  DIFFERENCES (worktree is NOT reproduced by the patch set):"
    sed 's/^/    /' "${WORK}/diff.txt"
    fail=1
fi

echo "== reverse-apply (descending) =="
for ((i=${#PATCHES[@]}-1; i>=0; i--)); do
    if ! git -C "${REPLAY}" apply -R --whitespace=nowarn "${PATCHES[i]}" 2>/dev/null; then
        echo "  REVERSE FAILED: $(basename "${PATCHES[i]}")"
        fail=1
    fi
done
if diff -rq "${PRISTINE}" "${REPLAY}" > "${WORK}/rdiff.txt"; then
    echo "  back to pristine HEAD"
else
    echo "  RESIDUE after reversing the whole stack:"
    sed 's/^/    /' "${WORK}/rdiff.txt"
    fail=1
fi

if [[ ${fail} -ne 0 ]]; then
    echo "RESULT: FAIL"
    exit 1
fi
echo "RESULT: PASS"
