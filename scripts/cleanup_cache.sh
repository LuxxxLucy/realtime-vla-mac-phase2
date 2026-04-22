#!/usr/bin/env bash
# cleanup_cache.sh — free pi0_cli's ANE specialization cache and any stray
# compile leftovers from /var/folders/.../T/.
#
# Context: CoreML writes one ANE specialization bundle per (mlpackage,
# compute-unit, OS-build) into ~/Library/Caches/<bundle-id>/com.apple.e5rt.e5bundlecache
# and never evicts at normal disk levels. Every run_all.sh adds ~12 GB and
# it takes real disk pressure (cache_delete under APFS low-space) for
# macOS to reclaim. We purge here before it snowballs. The first bench
# after a purge pays a one-time ~0.4-0.7 s ANE recompile in preload (not
# in the 10-iter p50), then the cache warms back up.
#
# Stray compileModelAtURL: outputs in /var/folders/*/T/ are caught by the
# atexit handler in Pi0CompileAndLoad during a clean process exit, but
# SIGKILL / debugger stops can leak — sweep those here too.

set -eu

BUNDLE_CACHE="$HOME/Library/Caches/pi0_cli/com.apple.e5rt.e5bundlecache"
TMPDIR_ROOT="$(getconf DARWIN_USER_TEMP_DIR)"

before_bundle=0
if [ -d "$BUNDLE_CACHE" ]; then
    before_bundle=$(du -sk "$BUNDLE_CACHE" 2>/dev/null | awk '{print $1}')
    rm -rf "$BUNDLE_CACHE"
fi

before_tmp=0
tmp_n=0
if [ -d "$TMPDIR_ROOT" ]; then
    before_tmp=$(find "$TMPDIR_ROOT" -maxdepth 1 -name '*.mlmodelc' -type d 2>/dev/null \
                 | xargs -I{} du -sk "{}" 2>/dev/null | awk '{s+=$1} END {print s+0}')
    tmp_n=$(find "$TMPDIR_ROOT" -maxdepth 1 -name '*.mlmodelc' -type d 2>/dev/null | wc -l | tr -d ' ')
    find "$TMPDIR_ROOT" -maxdepth 1 -name '*.mlmodelc' -type d -print0 2>/dev/null \
        | xargs -0 -n 50 rm -rf 2>/dev/null || true
fi

mb() { awk -v k="$1" 'BEGIN{printf "%.1f", k/1024}'; }

printf '[cleanup] e5bundlecache : freed %s MB (%s)\n' "$(mb "$before_bundle")" "$BUNDLE_CACHE"
printf '[cleanup] /var/folders  : freed %s MB across %s .mlmodelc dirs\n' "$(mb "$before_tmp")" "$tmp_n"

free=$(df -k / | awk 'NR==2 {print $4}')
printf '[cleanup] / free        : %s GB\n' "$(awk -v k="$free" 'BEGIN{printf "%.1f", k/1024/1024}')"
