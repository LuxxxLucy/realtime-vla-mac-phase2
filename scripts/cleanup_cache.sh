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
#
# --------------------------------------------------------------------
# Path B — content-addressed persistent compile cache (design, deferred)
# --------------------------------------------------------------------
# The current "cleanup on exit + purge script" is Path A. Path B replaces
# the leak at its source: the file-metadata tuple (size + mtime + inode of
# the compiled .mlmodelc) determines the e5rt bundle-cache hit key (Apple
# dev-forum 768367). Because compileModelAtURL: writes into TMPDIR with a
# fresh UUID each run, the tuple changes every call and the e5rt cache
# never hits. Fix: compile once into a stable path, reuse the path
# forever.
#
# Reference implementation: pytorch/executorch
#   backends/apple/coreml/runtime/delegate/ETCoreMLAssetManager.mm:171,
#   195, 209 — identifier-keyed persistent cache + moveItemAtURL:.
#
# Sketch:
#
#   // In Pi0Types.m, replace Pi0CompileAndLoad:
#   MLModel* Pi0CompileAndLoad(NSString* packagePath,
#                              MLModelConfiguration* cfg,
#                              NSError** error)
#   {
#       // Key on (sha256 of mlpackage dir tree) + compute-units +
#       // specializationStrategy. Stable across runs, invalidated when
#       // the source package or the optimization hints change.
#       NSString* key = pi0_cache_key(packagePath, cfg);
#       NSURL* cached = [Pi0CacheDir URLByAppendingPathComponent:
#                        [key stringByAppendingPathExtension:@"mlmodelc"]];
#
#       if (![[NSFileManager defaultManager] fileExistsAtPath:cached.path]) {
#           NSURL* tmp = [MLModel compileModelAtURL:
#                         [NSURL fileURLWithPath:packagePath] error:error];
#           if (!tmp) return nil;
#           // Atomically move into the persistent cache. moveItemAtURL:
#           // fails if another process compiled first; retry-then-read
#           // in that case.
#           if (![[NSFileManager defaultManager]
#                   moveItemAtURL:tmp toURL:cached error:error]) {
#               [[NSFileManager defaultManager] removeItemAtURL:tmp error:NULL];
#               if (![[NSFileManager defaultManager]
#                       fileExistsAtPath:cached.path]) return nil;
#           }
#       }
#       return [MLModel modelWithContentsOfURL:cached
#                                configuration:cfg error:error];
#   }
#
#   // Pi0CacheDir: ~/Library/Caches/pi0_cli/coreml-cache/
#   // Eviction: LRU by access time, cap 20 GB. A nightly `find … -atime
#   // +7 -delete` is enough for research use; production would want an
#   // in-process evictor.
#
# What Path B delivers:
#   1. 12 GB/run e5rt growth → ~0 GB/run (stable file-metadata = cache
#      hits; new bundles only on first compile per (package, cfg) tuple).
#   2. Process start drops from ~30 s preload to ~1 s on cache hit (skip
#      compileModelAtURL: entirely).
#   3. atexit handler becomes a belt-and-suspenders sweep for the rare
#      compile-error path that left a scratch dir in TMPDIR.
#
# Why deferred: Path A covers the disk-leak symptom in ~40 LOC. Path B
# needs SHA-256 streaming over mlpackage trees, LRU eviction, and a
# regression pass over every preloadEngine: call site — probably 300+
# LOC and one focused session. Revisit once Track-A levers (L1, L3) are
# measured, because L1's re-exported mlpackages invalidate the cache
# anyway; better to land Path B after the mlpackages stabilise.

set -eu

BUNDLE_CACHE="$HOME/Library/Caches/pi0_cli/com.apple.e5rt.e5bundlecache"
PI0_PERSIST="$HOME/Library/Caches/pi0_cli/coreml-cache"
PYTHON_BUNDLE="$HOME/Library/Caches/python/com.apple.e5rt.e5bundlecache"
TMPDIR_ROOT="$(getconf DARWIN_USER_TEMP_DIR)"

before_bundle=0
if [ -d "$BUNDLE_CACHE" ]; then
    before_bundle=$(du -sk "$BUNDLE_CACHE" 2>/dev/null | awk '{print $1}')
    rm -rf "$BUNDLE_CACHE"
fi
# Python's e5rt cache (created by uv-run python loading mlpackages during
# export validation). Same lifecycle as pi0_cli's bundle cache; not touched
# previously and grew to 47 GB during a 9-split sweep.
before_python=0
if [ -d "$PYTHON_BUNDLE" ]; then
    before_python=$(du -sk "$PYTHON_BUNDLE" 2>/dev/null | awk '{print $1}')
    rm -rf "$PYTHON_BUNDLE"
fi
# pi0_cli's persistent compile cache (Path-B style). DO NOT wipe between
# every split: empirically, after-wipe runs measure 4-5x slower L (gpu/ane
# stay at 0W during L, indicating CPU fallback — the cache miss path
# produces a degraded compile). Wipe ONLY when free disk falls below
# 25 GB, which covers ~3 split worth of headroom.
free_kb=$(df -k / | awk 'NR==2 {print $4}')
free_gb=$((free_kb / 1024 / 1024))
before_persist=0
if [ -d "$PI0_PERSIST" ] && [ $free_gb -lt 25 ]; then
    before_persist=$(du -sk "$PI0_PERSIST" 2>/dev/null | awk '{print $1}')
    rm -rf "$PI0_PERSIST"
    echo "[cleanup] pi0_persist wipe TRIGGERED (free=${free_gb}GB < 25GB)"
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
printf '[cleanup] python e5     : freed %s MB (%s)\n' "$(mb "$before_python")" "$PYTHON_BUNDLE"
printf '[cleanup] pi0 persist   : freed %s MB (%s)\n' "$(mb "$before_persist")" "$PI0_PERSIST"
printf '[cleanup] /var/folders  : freed %s MB across %s .mlmodelc dirs\n' "$(mb "$before_tmp")" "$tmp_n"

free=$(df -k / | awk 'NR==2 {print $4}')
printf '[cleanup] / free        : %s GB\n' "$(awk -v k="$free" 'BEGIN{printf "%.1f", k/1024/1024}')"
