#!/bin/sh
# Vercel's ignored build step: 0 skips, any nonzero exit builds.
# Compare the entire push, never just HEAD^ (multi-commit pushes are common).
base=${VERCEL_GIT_PREVIOUS_SHA:-}
case "$base" in ''|*[!a-fA-F0-9]*) exit 1 ;; esac
[ "${#base}" -eq 40 ] || exit 1
# Allow explicit redeploys of the same revision, e.g. after an env change.
head=$(git rev-parse HEAD) || exit 1
[ "$base" != "$head" ] || exit 1
git diff --quiet "$base" HEAD -- . \
  ':(exclude)docs/**' ':(exclude)tests/**' ':(exclude)archive/**' \
  ':(exclude).github/**' ':(exclude).agents/**' ':(exclude)tools/**' \
  ':(exclude)content_engine/cache/**' ':(exclude)data/raw/**' \
  ':(exclude)requirements-local.txt' ':(exclude,glob)*.md' || exit 1
exit 0
