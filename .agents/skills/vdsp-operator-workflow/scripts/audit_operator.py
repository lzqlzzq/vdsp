#!/usr/bin/env python3
"""Static cross-codegen, lowered-IR, symbol, shader, and ABI auditor for vdsp operators.

Used by Stages T2b and T4 of `vdsp-operator-workflow` to enforce hard binary and
portability gates without requiring physical ARM64/macOS/GPU devices.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import shutil
import subprocess
import sys


CPU_TARGETS = [
    ("x86_64_linux_sse2", "x86-64-linux-user_context-no_runtime"),
    ("x86_64_linux_avx2", "x86-64-linux-avx-avx2-fma-user_context-no_runtime"),
    ("x86_64_osx_multi", "x86-64-osx-avx-avx2-fma-user_context-no_runtime,x86-64-osx-user_context-no_runtime"),
    ("arm64_linux_neon", "arm-64-linux-user_context-no_runtime"),
    ("arm64_osx_neon", "arm-64-osx-user_context-no_runtime"),
]

GPU_TARGETS = [
    ("cuda_sm70", "x86-64-linux-cuda-cuda_capability_70-user_context-no_runtime"),
    ("opencl", "x86-64-linux-opencl-user_context-no_runtime"),
    ("metal_arm64", "arm-64-macos-metal-user_context-no_runtime"),
]

FORBIDDEN_ALLOC_RE = re.compile(r"\s_?(malloc|vdsp_rt_malloc)$", re.MULTILINE)
FORBIDDEN_IDIV_RE = re.compile(r"\s(i?div[qlwb]?|[su]div)\s", re.MULTILINE)
FORBIDDEN_METAL_64_RE = re.compile(r"\b(u?long\d*|u?int64(_t)?|double\d*|float64|[iu]64)\b", re.IGNORECASE)
FORBIDDEN_LIB_RE = re.compile(r"(libsoxr|libHalide|libLLVM|libclang)", re.IGNORECASE)


def pick_tool(*names: str) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def check_staged_allocations(stmt_path: pathlib.Path) -> list[str]:
    """Allow heap storage only outside loops in the entry function."""
    issues: list[str] = []
    # Halide can print a parallel loop inline or outline its body into
    # an internal *_par_for_* closure. Neither may allocate heap storage.
    stack: list[bool] = []
    for number, line in enumerate(stmt_path.read_text(encoding="utf-8").splitlines(), 1):
        disallow = bool(re.match(r"\s*(?:internal\s+func\s|(?:parallel|for)\s*\()", line))
        if (disallow or any(stack)) and re.search(r"\ballocate\s+|\b(?:vdsp_rt_|halide_)?malloc\(", line):
            # Only explicit, constant-sized stack vectors can bypass the heap
            # check. Verify the emitted worker relocations independently below.
            fixed = re.fullmatch(
                r"\s*allocate [\w.$]+\[(?:float|u?int)(8|16|32|64) \* ([1-9]\d*)\] in Stack\s*", line)
            if not fixed or int(fixed[1]) * int(fixed[2]) > 512 * 8:
                issues.append(f"{stmt_path.name}:{number}: allocation inside loop or internal function")
        for brace in re.findall(r"[{}]", line):
            if brace == "{":
                stack.append(disallow)
            elif stack:
                stack.pop()
    return issues


def check_stmt_simd_loops(stmt_path: pathlib.Path) -> list[str]:
    text = stmt_path.read_text(encoding="utf-8", errors="replace")
    issues: list[str] = []
    # Stack-walk brace blocks to extract every innermost `for (...) { ... }`
    # containing vectorized `[ramp(` accesses (handles arbitrarily nested loops).
    for_header_re = re.compile(r"^\s*for \(([A-Za-z0-9_.$]+),.*\{\s*$")
    stack: list[tuple[str | None, list[str], bool]] = []
    simd_loops = 0
    for line in text.splitlines():
        m = for_header_re.match(line)
        if m:
            for idx, (lv, bl, _) in enumerate(stack):
                if lv is not None:
                    stack[idx] = (lv, bl, True)
            stack.append((m.group(1), [], False))
            continue
        opens = line.count("{")
        closes = line.count("}")
        for lv, bl, _ in stack:
            if lv is not None:
                bl.append(line)
        for _ in range(opens):
            stack.append((None, [], False))
        for _ in range(closes):
            if not stack:
                break
            loop_var, body_lines, has_child_for = stack.pop()
            if loop_var is not None and not has_child_for:
                body = "\n".join(body_lines)
                if "[ramp(" not in body:
                    continue
                simd_loops += 1
                if re.search(r"\bif \(", body):
                    issues.append(f"{stmt_path.name}: conditional `if` inside vectorized loop `{loop_var}`")
                if re.search(r"\bclamp\(|\bmin\(|\bmax\(", body):
                    issues.append(f"{stmt_path.name}: `clamp/min/max` inside vectorized loop `{loop_var}`")
    if simd_loops == 0 and "[ramp(" not in text:
        issues.append(f"{stmt_path.name}: no vectorized `[ramp(` statements found")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True, help="Operator short name, e.g. sinc_resample or biquad")
    parser.add_argument("--generator-bin", required=True, type=pathlib.Path, help="Compiled <operator>_generator executable")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path, help="Output directory for cross-codegen artifacts and report")
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="Variant generator params (repeatable), e.g. 'mode=table varlen=false'. Defaults to 'varlen=false' and 'varlen=true'.",
    )
    parser.add_argument("--cpu-types", default="float32,float64", help="Comma-separated CPU sample_type list")
    parser.add_argument("--gpu-types", default="float32", help="Comma-separated GPU sample_type list (empty to skip GPU)")
    parser.add_argument("--no-idiv-substr", action="append", default=[], help="Fail if integer divide instructions appear in objects matching this substring")
    parser.add_argument("--allow-staged-malloc", action="store_true",
                        help="Allow vdsp_rt_malloc for entry stages only. Reject heap allocations in loops and workers.")
    parser.add_argument("--check-clean-simd-loops", action="store_true", help="Assert innermost vectorized .stmt loops have zero if/clamp/min/max")
    parser.add_argument("--shared-lib", type=pathlib.Path, help="Optional built/installed libvdsp.so to audit dynamic symbols and ldd")
    args = parser.parse_args()

    gen_bin = args.generator_bin.resolve()
    if not gen_bin.is_file():
        print(f"error: generator binary not found: {gen_bin}", file=sys.stderr)
        return 2

    out_dir = args.out_dir.resolve()
    cross_dir = out_dir / "cross"
    cross_dir.mkdir(parents=True, exist_ok=True)

    variants = args.variant or ["varlen=false", "varlen=true"]
    cpu_types = [t.strip() for t in args.cpu_types.split(",") if t.strip()]
    gpu_types = [t.strip() for t in args.gpu_types.split(",") if t.strip()]
    gen_name = f"vdsp_{args.operator}"

    failures: list[str] = []
    notes: list[str] = []

    if args.allow_staged_malloc:
        notes.append("Allowed entry-stage runtime storage. Checked loop bodies for heap storage and worker relocations for malloc. Explicit fixed stack vectors up to 512 bytes are allowed.")

    nm_native = pick_tool("llvm-nm", "llvm-nm-14", "nm")
    nm_cross = pick_tool("llvm-nm", "llvm-nm-14")
    objdump_native = pick_tool("llvm-objdump", "llvm-objdump-14", "objdump")
    objdump_cross = pick_tool("llvm-objdump", "llvm-objdump-14")

    cpu_objects: list[tuple[pathlib.Path, bool]] = []
    stmt_files: list[pathlib.Path] = []
    metal_files: list[pathlib.Path] = []

    for v_idx, v_spec in enumerate(variants):
        v_tokens = v_spec.replace(",", " ").split()
        v_slug = "_".join(tok.replace("=", "-") for tok in v_tokens) or f"v{v_idx}"

        for t_label, target in CPU_TARGETS:
            is_cross_fmt = "osx" in t_label or "arm64" in t_label
            emit = "object" if "," in target and not args.allow_staged_malloc else "object,stmt"
            for stype in cpu_types:
                stem = f"{args.operator}_{v_slug}_{stype}_{t_label}"
                cmd = [
                    str(gen_bin),
                    "-g", gen_name,
                    "-n", stem,
                    "-f", stem,
                    "-e", emit,
                    "-o", str(cross_dir),
                    f"target={target}",
                    f"sample_type={stype}",
                    *v_tokens,
                    "runtime_prefixes.import=vdsp_rt_",
                    "runtime_prefixes.internal=vdsp_rt_internal_",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    failures.append(f"CPU codegen failed ({stem}): {res.stderr.strip()}")
                    continue
                objects = sorted(cross_dir.glob(f"{stem}*.o"))
                if not objects:
                    failures.append(f"CPU object missing: {stem}")
                for obj in objects:
                    cpu_objects.append((obj, is_cross_fmt))
                    stmt = obj.with_suffix(".stmt")
                    if stmt.is_file() and stmt.stat().st_size:
                        stmt_files.append(stmt)
                        if args.allow_staged_malloc:
                            failures.extend(check_staged_allocations(stmt))
                    elif args.allow_staged_malloc and not obj.name.endswith("_wrapper.o"):
                        failures.append(f"Missing allocation evidence for {obj.name}")

        for g_label, target in GPU_TARGETS:
            for stype in gpu_types:
                stem = f"{args.operator}_{v_slug}_{stype}_{g_label}"
                cmd = [
                    str(gen_bin),
                    "-g", gen_name,
                    "-n", stem,
                    "-f", stem,
                    "-e", "object,device_code",
                    "-o", str(cross_dir),
                    f"target={target}",
                    f"sample_type={stype}",
                    *v_tokens,
                    "runtime_prefixes.import=vdsp_rt_",
                    "runtime_prefixes.internal=vdsp_rt_internal_",
                ]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    failures.append(f"GPU codegen failed ({stem}): {res.stderr.strip()}")
                    continue
                dev_code = cross_dir / f"{stem}.device_code"
                if not dev_code.is_file() or dev_code.stat().st_size == 0:
                    failures.append(f"GPU device_code empty or missing: {stem}")
                elif "metal" in g_label:
                    metal_files.append(dev_code)

    notes.append(f"Generated {len(cpu_objects)} CPU object(s), {len(stmt_files)} stmt file(s), {len(metal_files)} Metal shader(s).")

    for obj, is_cross_fmt in cpu_objects:
        nm_bin = nm_cross if is_cross_fmt else nm_native
        if not nm_bin:
            notes.append(f"Skipped non-native nm scan for {obj.name} (llvm-nm unavailable)")
        else:
            res = subprocess.run([nm_bin, "-u", str(obj)], capture_output=True, text=True)
            if res.returncode != 0:
                failures.append(f"nm failed on {obj.name}: {res.stderr.strip()}")
            elif FORBIDDEN_ALLOC_RE.search(res.stdout):
                if (not args.allow_staged_malloc or obj.name.endswith("_wrapper.o")
                        or re.search(r"\s_?malloc$", res.stdout, re.MULTILINE)
                        or not obj.with_suffix(".stmt").is_file()):
                    failures.append(f"Heap allocation symbol (malloc/vdsp_rt_malloc) referenced in {obj.name}")

        check_div = any(sub in obj.name for sub in args.no_idiv_substr)
        if check_div or args.allow_staged_malloc:
            od_bin = objdump_cross if is_cross_fmt else objdump_native
            if not od_bin:
                if args.allow_staged_malloc:
                    failures.append(f"Missing worker relocation evidence for {obj.name} (llvm-objdump unavailable)")
                else:
                    notes.append(f"Skipped non-native objdump scan for {obj.name} (llvm-objdump unavailable)")
            else:
                res = subprocess.run([od_bin, "-dr", str(obj)], capture_output=True, text=True)
                if res.returncode != 0:
                    failures.append(f"objdump failed on {obj.name}: {res.stderr.strip()}")
                elif check_div and FORBIDDEN_IDIV_RE.search(res.stdout):
                    failures.append(f"Forbidden integer division instruction found in {obj.name}")
                if args.allow_staged_malloc:
                    worker = False
                    for line in res.stdout.splitlines():
                        symbol = re.match(r"^[0-9a-fA-F]+ <([^>]+)>:", line)
                        if symbol:
                            worker = "_par_for_" in symbol[1]
                        elif worker and re.search(r"\b_?(?:vdsp_rt_|halide_)?malloc\b", line):
                            failures.append(f"Worker malloc reference in {obj.name}: {line.strip()}")

    if args.check_clean_simd_loops:
        for stmt in stmt_files:
            failures.extend(check_stmt_simd_loops(stmt))

    for metal in metal_files:
        content = metal.read_text(encoding="utf-8", errors="replace")
        m = FORBIDDEN_METAL_64_RE.search(content)
        if m:
            failures.append(f"Forbidden 64-bit/double token `{m.group(0)}` in Metal shader {metal.name}")

    if args.shared_lib:
        lib = args.shared_lib.resolve()
        if not lib.is_file():
            failures.append(f"Shared library not found: {lib}")
        else:
            if nm_native:
                dyn = subprocess.run([nm_native, "-D", "--defined-only", str(lib)], capture_output=True, text=True)
                for line in dyn.stdout.splitlines():
                    parts = line.split()
                    if parts and parts[-1].startswith("halide_"):
                        failures.append(f"Exported unprefixed dynamic symbol `{parts[-1]}` in {lib.name}")
            ldd_bin = pick_tool("ldd")
            if ldd_bin:
                ldd = subprocess.run([ldd_bin, str(lib)], capture_output=True, text=True)
                m = FORBIDDEN_LIB_RE.search(ldd.stdout)
                if m:
                    failures.append(f"Forbidden runtime dependency `{m.group(0)}` in {lib.name}")

    summary = {
        "operator": args.operator,
        "passed": len(failures) == 0,
        "cpu_objects": len(cpu_objects),
        "stmt_files": len(stmt_files),
        "metal_shaders": len(metal_files),
        "notes": notes,
        "failures": failures,
    }
    (out_dir / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# Static Audit: `vdsp::{args.operator}`",
        "",
        f"- **Result**: {'PASS' if not failures else 'FAIL'}",
        f"- **CPU Objects Scanned**: {len(cpu_objects)}",
        f"- **Lowered `.stmt` Files Scanned**: {len(stmt_files)}",
        f"- **Metal Shaders Scanned**: {len(metal_files)}",
    ]
    for n in notes:
        md_lines.append(f"- **Note**: {n}")
    if failures:
        md_lines.extend(["", "## Failures", ""])
        for f in failures:
            md_lines.append(f"- {f}")
    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n".join(md_lines))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
