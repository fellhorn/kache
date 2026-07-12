//! CUDA `nvcc` compiler adapter.
//!
//! **CUDA caching is live for the single-source `-c` device compile.**
//! An `nvcc -c foo.cu -o foo.o` invocation gets a content-addressed cache
//! entry; an identical re-invocation restores the `.o` (and, when
//! requested, its `.d` dep-info sidecar) without running the whole nvcc
//! toolchain.
//!
//! ## Why whole-invocation caching (not decomposition)
//!
//! nvcc is a *driver*: a single `nvcc -c x.cu` fans out to `cudafe++`,
//! one `cicc` + `ptxas` pair per GPU architecture, `fatbinary`, and the
//! host C++ compiler, producing a pile of intermediates before the final
//! object. sccache caches each of those subcommands individually. kache
//! instead caches the **whole invocation as one entry**: on a miss it runs
//! real nvcc end-to-end and stores the final object; on a hit it restores
//! the object and skips the entire toolchain. This fits kache's
//! one-adapter-one-invocation model (see [`crate::compiler::cc`], the
//! nearest sibling) with no recursive sub-compilation machinery.
//!
//! ## The soundness problem, and how the key stays sound
//!
//! `nvcc -E` is an **unsound** cache key: it always defines `__CUDA_ARCH__`,
//! so host-only code guarded by `#ifndef __CUDA_ARCH__` is invisible in the
//! preprocessed output — two different sources can preprocess identically.
//!
//! kache sidesteps this by not hashing preprocessed output at all. The key
//! is built from:
//!   - nvcc's version **and** the host compiler's version (a host-cc
//!     upgrade changes the object) — via [`crate::probe`], memoized once
//!     per build;
//!   - the explicitly modeled, portable flags (compile mode, GPU
//!     arch/gencode, `-std`, `-O`, defines, and the verbatim `-X*`
//!     forwarding flags);
//!   - the **dependency closure**: the raw content of the source file plus
//!     every header `nvcc -M` reports, hashed file-by-file. Because raw
//!     *contents* are hashed (not preprocessed output), host-only
//!     `#ifndef __CUDA_ARCH__` code is captured regardless of preprocessing
//!     visibility — closing the `__CUDA_ARCH__` hole.
//!
//! Everything not modeled is refused (see [`NvccArgs::refuse_reasons`]),
//! so an unrecognized flag is never silently cached.
//!
//! ## Remote / cross-machine portability
//!
//! Objects are shared via S3 like rustc's, so the cached bytes must be
//! machine-independent. kache injects host `-ffile-prefix-map` rules (via
//! `-Xcompiler`) mapping the build/source roots to stable sentinels and
//! pins `SOURCE_DATE_EPOCH`, reusing the cc adapter's normalization
//! primitives. Remote-unsafe inputs — device debug (`-G`) and `native`
//! GPU archs (which resolve per-machine) — are refused in this phase.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

use super::cc::{
    CcPrefixMap, CC_BUILD_SENTINEL, absolutize_path, apply_cc_prefix_maps_to_bytes,
    effective_source_date_epoch, prefix_maps_from_roots, push_cwd_source_roots,
};
use super::{
    ArtifactKind, ArtifactSet, CompileResult, Compiler, CompilerAdapter, CompilerId, KeyCtx,
    RefuseReason, classify_by_filename,
};

pub const NVCC_ID: CompilerId = CompilerId::new("nvcc");
pub const ADAPTER: CompilerAdapter =
    CompilerAdapter::new(NVCC_ID, "CUDA nvcc compiler", NvccCompiler::recognizes);

/// Source extensions nvcc accepts as compilation input. `.cu` is the CUDA
/// case; the C/C++ extensions appear when nvcc is used as a host-only
/// driver. Anything else is left in `rest` for passthrough.
const NVCC_SOURCE_EXTENSIONS: &[&str] = &["cu", "cpp", "cxx", "cc", "c", "c++"];

/// What product nvcc was asked to build. Only [`NvccMode::Compile`] (a
/// `-c` device object) is cacheable in this phase; the rest refuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvccMode {
    /// `-c`: source → object. The cacheable mode.
    Compile,
    /// No compile-mode flag: compile + link to an executable / library.
    Link,
    /// `-dc` / `-dw` / `-rdc`: separable relocatable device compilation
    /// (carries a per-invocation `.module_id`; deferred).
    DeviceCompile,
    /// `-dlink`: device link step.
    DeviceLink,
    /// `-ptx` / `-cubin` / `-fatbin` / `--optix-ir`: standalone device
    /// artifact emission (deferred).
    DeviceArtifact,
    /// `-E`: preprocess only.
    Preprocess,
    /// `-M` / `-MM`: dependency generation only (a query, not a build).
    DepOnly,
    /// `--lib`: archive the objects.
    Lib,
}

/// Dependency-info generation request (`-MD` / `-MMD` / `-MF` / `-MT`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NvccDepInfo {
    /// `-MD` / `-MMD` actually asks for a depfile alongside the object.
    pub emit: bool,
    /// `-MD` (true, include system headers) vs `-MMD` (false).
    pub include_system: bool,
    /// `-MF <path>`: explicit depfile path (else derived from the object).
    pub output: Option<PathBuf>,
    /// `-MT <target>`: make-target override.
    pub target: Option<String>,
}

/// Parsed nvcc invocation.
#[derive(Debug, Clone)]
pub struct NvccArgs {
    /// argv[0] — the nvcc binary the wrapper was invoked as.
    pub program: String,
    /// argv[1..] verbatim — preserved for passthrough / re-execution.
    pub rest: Vec<String>,
    /// Source files (`.cu`, and C/C++ when used host-only).
    pub sources: Vec<PathBuf>,
    /// Output path from `-o` / `--output-file`. `None` = nvcc default.
    pub output: Option<PathBuf>,
    /// What product nvcc was asked to build.
    pub mode: NvccMode,
    /// Preprocessor defines (`-D…` / `--define-macro …`), verbatim, in
    /// declaration order. Folded into the key: they change macro
    /// expansion, which the raw-content dependency hash does not see.
    pub defines: Vec<String>,
    /// Preprocessor undefs (`-U…`), verbatim.
    pub undefines: Vec<String>,
    /// GPU codegen tokens (`-arch` / `-gencode` / `-code` and their
    /// `--gpu-*` long forms), verbatim. Sorted into the key.
    pub gpu_codegen: Vec<String>,
    /// Language standard (`-std=` / `--std`), without the prefix.
    pub std: Option<String>,
    /// Optimization token as written (`-O2`, `-O3`, …).
    pub optimization: Option<String>,
    /// Any host debug flag (`-g`) is present.
    pub host_debug: bool,
    /// Device debug (`-G`) is present — refused (remote-unsafe).
    pub device_debug: bool,
    /// `-ccbin` / `--compiler-bindir` value: the host compiler selector.
    pub ccbin: Option<String>,
    /// Verbatim `-Xcompiler` / `-Xptxas` / `-Xcudafe` / `-Xcicc` /
    /// `-Xnvlink` / `-Xfatbin` / `--compiler-options` values. Folded into
    /// the key verbatim (kache can't model their effect, so a different
    /// value is a different key — never a miscache).
    pub x_flags: Vec<String>,
    /// Dependency-info request, if any.
    pub depinfo: Option<NvccDepInfo>,
    /// Relocatable device code requested (`-rdc=true` / `--relocatable-
    /// device-code=true`) — forces [`NvccMode::DeviceCompile`] semantics.
    pub rdc: bool,
    /// `-keep` / `--save-temps`: keep intermediates (side effects; refused).
    pub keep: bool,
    /// Flags kache does not recognize. Non-empty → refuse (never miscache).
    pub unknown_flags: Vec<String>,
}

/// One row of the nvcc flag allow-list: how to recognize a flag and what
/// it does. Anything not matched by a row lands in
/// [`NvccArgs::unknown_flags`] and refuses caching.
struct NvccArgSpec {
    /// Exact long/short spellings this row matches (e.g. `-I`,
    /// `--include-path`).
    names: &'static [&'static str],
    /// Whether the flag consumes the following argv token as its value.
    /// Attached forms (`-Ifoo`, `--std=c++17`) are handled separately.
    takes_value: bool,
    action: NvccAction,
}

#[derive(Clone, Copy)]
enum NvccAction {
    Mode(NvccMode),
    Output,
    Define,
    Undefine,
    Include,
    Std,
    Optimization,
    HostDebug,
    DeviceDebug,
    Ccbin,
    GpuCodegen,
    XFlag,
    DepEmit { include_system: bool },
    DepOutput,
    DepTarget,
    DepFlagOnly,
    Rdc,
    Keep,
    /// Recognized but inert for object bytes (diagnostics, `-t`, etc.).
    Ignore,
}

/// The nvcc flag allow-list. Deliberately curated rather than exhaustive:
/// any flag not present here refuses, so kache never silently caches an
/// invocation it doesn't understand.
static NVCC_ARG_SPECS: &[NvccArgSpec] = &[
    // Compilation modes.
    spec(&["-c", "--compile"], false, NvccAction::Mode(NvccMode::Compile)),
    spec(&["-dc", "--device-c", "-dw", "--device-w"], false, NvccAction::Mode(NvccMode::DeviceCompile)),
    spec(&["-dlink", "--device-link"], false, NvccAction::Mode(NvccMode::DeviceLink)),
    spec(&["-ptx", "--ptx", "-cubin", "--cubin", "-fatbin", "--fatbin", "--optix-ir"], false, NvccAction::Mode(NvccMode::DeviceArtifact)),
    spec(&["-E", "--preprocess"], false, NvccAction::Mode(NvccMode::Preprocess)),
    spec(&["-M", "--generate-dependencies", "-MM", "--generate-nonsystem-dependencies"], false, NvccAction::Mode(NvccMode::DepOnly)),
    spec(&["-lib", "--lib"], false, NvccAction::Mode(NvccMode::Lib)),
    // Output.
    spec(&["-o", "--output-file"], true, NvccAction::Output),
    // Preprocessor.
    spec(&["-D", "--define-macro"], true, NvccAction::Define),
    spec(&["-U", "--undefine-macro"], true, NvccAction::Undefine),
    spec(&["-I", "--include-path"], true, NvccAction::Include),
    spec(&["-isystem", "--system-include"], true, NvccAction::Include),
    spec(&["-include", "--pre-include"], true, NvccAction::XFlag),
    // Language / optimization / debug.
    spec(&["-std", "--std"], true, NvccAction::Std),
    spec(&["-O", "--optimize"], true, NvccAction::Optimization),
    spec(&["-g", "--debug"], false, NvccAction::HostDebug),
    spec(&["-G", "--device-debug"], false, NvccAction::DeviceDebug),
    spec(&["-lineinfo", "--generate-line-info"], false, NvccAction::Ignore),
    // GPU codegen.
    spec(&["-arch", "--gpu-architecture"], true, NvccAction::GpuCodegen),
    spec(&["-code", "--gpu-code"], true, NvccAction::GpuCodegen),
    spec(&["-gencode", "--generate-code"], true, NvccAction::GpuCodegen),
    spec(&["-maxrregcount", "--maxrregcount"], true, NvccAction::XFlag),
    // Host-compiler selection / forwarding.
    spec(&["-ccbin", "--compiler-bindir"], true, NvccAction::Ccbin),
    spec(&["-Xcompiler", "--compiler-options"], true, NvccAction::XFlag),
    spec(&["-Xptxas", "--ptxas-options"], true, NvccAction::XFlag),
    spec(&["-Xcudafe"], true, NvccAction::XFlag),
    spec(&["-Xcicc"], true, NvccAction::XFlag),
    spec(&["-Xnvlink", "--nvlink-options"], true, NvccAction::XFlag),
    spec(&["-Xfatbin", "--fatbin-options"], true, NvccAction::XFlag),
    // Common CUDA feature flags (portable, fold verbatim via XFlag).
    spec(&["--expt-relaxed-constexpr"], false, NvccAction::XFlag),
    spec(&["--expt-extended-lambda", "--extended-lambda"], false, NvccAction::XFlag),
    spec(&["--use_fast_math", "-use_fast_math"], false, NvccAction::XFlag),
    spec(&["--restrict", "-restrict"], false, NvccAction::XFlag),
    spec(&["-m64", "-m32", "--machine"], false, NvccAction::XFlag),
    spec(&["-rdc", "--relocatable-device-code"], true, NvccAction::Rdc),
    spec(&["--forward-unknown-to-host-compiler", "--forward-unknown-opts"], false, NvccAction::XFlag),
    // Dependency info.
    spec(&["-MD", "--generate-dependencies-with-compile"], false, NvccAction::DepEmit { include_system: true }),
    spec(&["-MMD", "--generate-nonsystem-dependencies-with-compile"], false, NvccAction::DepEmit { include_system: false }),
    spec(&["-MF", "--dependency-output"], true, NvccAction::DepOutput),
    spec(&["-MT", "--dependency-target-name"], true, NvccAction::DepTarget),
    spec(&["-MP"], false, NvccAction::DepFlagOnly),
    // Local scratch / parallelism (inert for object bytes).
    spec(&["-keep", "--keep", "--save-temps"], false, NvccAction::Keep),
    spec(&["-keep-dir", "--keep-dir"], true, NvccAction::Ignore),
    spec(&["-t", "--threads"], true, NvccAction::Ignore),
    spec(&["-w", "--disable-warnings"], false, NvccAction::Ignore),
    spec(&["--source-in-ptx"], false, NvccAction::Ignore),
];

const fn spec(names: &'static [&'static str], takes_value: bool, action: NvccAction) -> NvccArgSpec {
    NvccArgSpec {
        names,
        takes_value,
        action,
    }
}

impl NvccArgs {
    /// Parse a raw nvcc argv into the modeled representation. Never fails
    /// on unknown flags — those are collected into `unknown_flags` so
    /// [`refuse_reasons`](Self::refuse_reasons) can turn them into a clean
    /// passthrough rather than a hard error.
    pub fn parse(args: &[String]) -> Result<Self> {
        let program = args
            .first()
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("empty nvcc argv"))?;
        let rest = args[1..].to_vec();

        let mut parsed = NvccArgs {
            program,
            rest: rest.clone(),
            sources: Vec::new(),
            output: None,
            mode: NvccMode::Link, // default: no -c means compile+link
            defines: Vec::new(),
            undefines: Vec::new(),
            gpu_codegen: Vec::new(),
            std: None,
            optimization: None,
            host_debug: false,
            device_debug: false,
            ccbin: None,
            x_flags: Vec::new(),
            depinfo: None,
            rdc: false,
            keep: false,
            unknown_flags: Vec::new(),
        };
        // -c wins over a defaulted Link, but an explicit narrower mode
        // (ptx/dlink/…) must not be overwritten by a later -c. We track
        // whether a real mode flag has been seen.
        let mut mode_set = false;

        let mut i = 0;
        while i < rest.len() {
            let arg = &rest[i];
            // Response files: unsupported (would hide flags from the
            // allow-list). Flagged as unknown so caching refuses.
            if let Some(stripped) = arg.strip_prefix('@') {
                parsed.unknown_flags.push(format!("@{stripped}"));
                i += 1;
                continue;
            }
            if !arg.starts_with('-') {
                if looks_like_source(arg) {
                    parsed.sources.push(PathBuf::from(arg));
                }
                // Non-flag, non-source positionals (link libs by path,
                // objects) are left alone; mode/refuse logic handles them.
                i += 1;
                continue;
            }

            match match_spec(arg) {
                Some((matched, value_form)) => {
                    let value = match value_form {
                        ValueForm::Attached(v) => Some(v),
                        ValueForm::Separate if matched.takes_value => {
                            let v = rest.get(i + 1).cloned();
                            if v.is_some() {
                                i += 1;
                            }
                            v
                        }
                        ValueForm::Separate => None,
                    };
                    apply_action(&mut parsed, matched.action, value, &mut mode_set);
                }
                None => parsed.unknown_flags.push(arg.clone()),
            }
            i += 1;
        }

        Ok(parsed)
    }

    /// Reasons this invocation must bypass the cache. Empty = cacheable.
    pub fn refuse_reasons(&self, extra_allowlist_flags: &[String]) -> Vec<RefuseReason> {
        let mut reasons = Vec::new();

        // Query / probe modes are not compilations at all.
        if matches!(self.mode, NvccMode::Preprocess | NvccMode::DepOnly) {
            reasons.push(RefuseReason::NotPrimary);
            return reasons;
        }

        if self.mode != NvccMode::Compile {
            reasons.push(RefuseReason::Unsupported(
                "nvcc non -c mode (link / device-link / ptx / cubin / fatbin / lib) — not yet",
            ));
        }
        if self.rdc || self.mode == NvccMode::DeviceCompile {
            reasons.push(RefuseReason::Unsupported(
                "nvcc relocatable / separable device code (-rdc / -dc) — not yet",
            ));
        }
        if self.sources.len() != 1 {
            reasons.push(RefuseReason::Unsupported(
                "nvcc multi-source or source-less compile — not yet",
            ));
        }
        if self.device_debug {
            reasons.push(RefuseReason::Unsupported(
                "nvcc device debug (-G) — not yet (remote object portability)",
            ));
        }
        if self.keep {
            reasons.push(RefuseReason::Unsupported(
                "nvcc -keep / --save-temps (intermediate side effects) — not yet",
            ));
        }
        if self.has_native_arch() {
            reasons.push(RefuseReason::Unsupported(
                "nvcc native GPU arch (resolves per-machine, not portable) — not yet",
            ));
        }
        for flag in &self.unknown_flags {
            if extra_allowlist_flags.iter().any(|a| a == flag) {
                continue;
            }
            reasons.push(RefuseReason::Unsupported(unknown_flag_detail(flag)));
        }

        reasons
    }

    /// Does any GPU codegen token request the host-resolved `native`
    /// architecture (nvcc 12+)? Such objects are machine-specific.
    fn has_native_arch(&self) -> bool {
        self.gpu_codegen.iter().any(|t| t.contains("native"))
    }

    /// The object file this compile produces: explicit `-o`, else the
    /// source stem with `.o`.
    pub fn object_output_path(&self) -> Option<PathBuf> {
        if let Some(o) = &self.output {
            return Some(o.clone());
        }
        let stem = self.sources.first()?.file_stem()?;
        Some(PathBuf::from(format!("{}.o", stem.to_string_lossy())))
    }

    /// The dep-info file produced when `-MD` / `-MMD` is active.
    pub fn depinfo_output_path(&self) -> Option<PathBuf> {
        let depinfo = self.depinfo.as_ref()?;
        if !depinfo.emit {
            return None;
        }
        if let Some(output) = &depinfo.output {
            return Some(output.clone());
        }
        let mut object = self.object_output_path()?;
        object.set_extension("d");
        Some(object)
    }

    /// Target GPU arch string for metadata (first arch token, else host).
    pub fn cache_target_arch(&self) -> String {
        self.gpu_codegen
            .iter()
            .find_map(|t| {
                t.split(['=', ',']).find_map(|p| {
                    p.strip_prefix("compute_")
                        .or_else(|| p.strip_prefix("sm_"))
                        .map(|_| p.to_string())
                })
            })
            .unwrap_or_else(|| std::env::consts::ARCH.to_string())
    }

    /// The configuration-identifying subset of `rest` — per-TU noise
    /// (source files, `-o` and its value, dep-file flags) removed. The
    /// `nvcc --dryrun` probe is memoized on this, so every TU of a build
    /// that shares a flag set reuses one probe record.
    pub fn config_args(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut iter = self.rest.iter();
        let drops_value: &[&str] = &["-o", "--output-file", "-MF", "-MT"];
        while let Some(arg) = iter.next() {
            if drops_value.contains(&arg.as_str()) {
                iter.next();
            } else if self.sources.iter().any(|s| s.to_str() == Some(arg.as_str())) {
                // per-TU source
            } else {
                out.push(arg.clone());
            }
        }
        out
    }
}

/// How a flag carried its value.
enum ValueForm {
    /// `-Ifoo`, `--std=c++17`.
    Attached(String),
    /// `-I foo` (value is the next argv token).
    Separate,
}

/// Match a single argv flag against the allow-list, handling both the
/// separate (`-I foo`) and attached (`-Ifoo`, `--std=c++17`) forms.
fn match_spec(arg: &str) -> Option<(&'static NvccArgSpec, ValueForm)> {
    // Exact match (separate value form or bare flag).
    for row in NVCC_ARG_SPECS {
        if row.names.contains(&arg) {
            return Some((row, ValueForm::Separate));
        }
    }
    // `--name=value` attached long form.
    if let Some((name, value)) = arg.split_once('=') {
        for row in NVCC_ARG_SPECS {
            if row.takes_value && row.names.contains(&name) {
                return Some((row, ValueForm::Attached(value.to_string())));
            }
        }
    }
    // `-Xfoo` / `-Ifoo` / `-DFOO` attached short form: longest matching
    // prefix among value-taking short (single-dash) spellings.
    let mut best: Option<(&'static NvccArgSpec, &'static str)> = None;
    for row in NVCC_ARG_SPECS {
        if !row.takes_value {
            continue;
        }
        for name in row.names {
            // Only single-dash short spellings attach without `=`.
            if name.starts_with("--") || name.len() < 2 {
                continue;
            }
            if arg.len() > name.len()
                && arg.starts_with(name)
                && best.is_none_or(|(_, b)| name.len() > b.len())
            {
                best = Some((row, name));
            }
        }
    }
    best.map(|(row, name)| (row, ValueForm::Attached(arg[name.len()..].to_string())))
}

/// Apply a matched flag's action to the parse state.
fn apply_action(parsed: &mut NvccArgs, action: NvccAction, value: Option<String>, mode_set: &mut bool) {
    match action {
        NvccAction::Mode(mode) => {
            // First explicit mode wins; a later `-c` never downgrades a
            // narrower mode already set.
            if !*mode_set {
                parsed.mode = mode;
                *mode_set = true;
            }
        }
        NvccAction::Output => parsed.output = value.map(PathBuf::from),
        NvccAction::Define => {
            if let Some(v) = value {
                parsed.defines.push(v);
            }
        }
        NvccAction::Undefine => {
            if let Some(v) = value {
                parsed.undefines.push(v);
            }
        }
        NvccAction::Include => { /* modeled via the dependency closure, not the key */ }
        NvccAction::Std => parsed.std = value,
        NvccAction::Optimization => {
            // `-O` attaches its level (`-O2`); the separate form is rare.
            parsed.optimization = Some(match value {
                Some(v) if !v.is_empty() => format!("-O{v}"),
                _ => "-O".to_string(),
            });
        }
        NvccAction::HostDebug => parsed.host_debug = true,
        NvccAction::DeviceDebug => parsed.device_debug = true,
        NvccAction::Ccbin => parsed.ccbin = value,
        NvccAction::GpuCodegen => {
            if let Some(v) = value {
                parsed.gpu_codegen.push(v);
            }
        }
        NvccAction::XFlag => {
            if let Some(v) = value {
                parsed.x_flags.push(v);
            }
        }
        NvccAction::DepEmit { include_system } => {
            let d = parsed.depinfo.get_or_insert_with(NvccDepInfo::default);
            d.emit = true;
            d.include_system = include_system;
        }
        NvccAction::DepOutput => {
            let d = parsed.depinfo.get_or_insert_with(NvccDepInfo::default);
            d.output = value.map(PathBuf::from);
        }
        NvccAction::DepTarget => {
            let d = parsed.depinfo.get_or_insert_with(NvccDepInfo::default);
            d.target = value;
        }
        NvccAction::DepFlagOnly => {
            parsed.depinfo.get_or_insert_with(NvccDepInfo::default);
        }
        NvccAction::Rdc => {
            // `-rdc=true` / `--relocatable-device-code=true`.
            parsed.rdc = value.as_deref().map(str_is_true).unwrap_or(true);
        }
        NvccAction::Keep => parsed.keep = true,
        NvccAction::Ignore => {}
    }
}

fn str_is_true(v: &str) -> bool {
    matches!(v.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

/// Stable, leaked detail string for an unknown-flag refusal (the
/// [`RefuseReason::Unsupported`] payload is `&'static str`).
fn unknown_flag_detail(flag: &str) -> &'static str {
    Box::leak(format!("nvcc unsupported flag `{flag}` — not yet").into_boxed_str())
}

/// Whether a positional argument looks like an nvcc source file.
fn looks_like_source(arg: &str) -> bool {
    Path::new(arg)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| NVCC_SOURCE_EXTENSIONS.contains(&ext))
}

#[derive(Default)]
pub struct NvccCompiler {
    /// User-declared flags (issue #95 analogue) that kache's allow-list
    /// doesn't model but the user opted into caching. A flag here stops
    /// refusing and is folded verbatim into the cache key.
    extra_allowlist_flags: Vec<String>,
}

impl NvccCompiler {
    /// Construct with no extra allow-list (used by tests and future
    /// call sites; the wrapper passes the cc allow-list through
    /// [`with_extra_allowlist_flags`](Self::with_extra_allowlist_flags)).
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_extra_allowlist_flags(extra_allowlist_flags: Vec<String>) -> Self {
        Self {
            extra_allowlist_flags,
        }
    }

    /// Does this argv invoke nvcc? Matches the `nvcc` basename (with an
    /// optional `.exe`), path-prefixed or not.
    pub fn recognizes(args: &[String]) -> bool {
        let Some(arg0) = args.first() else {
            return false;
        };
        let Some(name) = super::command_basename(arg0) else {
            return false;
        };
        super::strip_windows_exe_suffix(name) == "nvcc"
    }
}

impl Compiler for NvccCompiler {
    type Parsed = NvccArgs;

    fn id(&self) -> CompilerId {
        NVCC_ID
    }

    fn parse(&self, args: &[String]) -> Result<NvccArgs> {
        NvccArgs::parse(args)
    }

    fn refuse_reasons(&self, parsed: &NvccArgs) -> Vec<RefuseReason> {
        parsed.refuse_reasons(&self.extra_allowlist_flags)
    }

    fn cache_key(&self, parsed: &NvccArgs, ctx: &KeyCtx<'_, '_>) -> Result<String> {
        // Preconditions (guaranteed by the wrapper checking refuse_reasons
        // first): `-c` mode, exactly one source, no remote-unsafe flags.
        let mut hasher = blake3::Hasher::new();
        let prefix_maps = nvcc_prefix_maps(parsed);

        hasher.update(b"nvcc_key_version:");
        hasher.update(crate::cache_key::CACHE_KEY_VERSION.to_string().as_bytes());
        hasher.update(b"\n");

        // Compiler identity: nvcc basename + memoized nvcc & host versions.
        let program_name = Path::new(&parsed.program)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(parsed.program.as_str());
        hasher.update(b"compiler:");
        hasher.update(program_name.as_bytes());
        hasher.update(b"\n");

        let config_args = parsed.config_args();
        let resolved = crate::probe::probe(
            ctx.cache_dir,
            &crate::probe::NvccProber,
            &crate::probe::ProbeRequest {
                compiler: &parsed.program,
                args: &parsed.rest,
                key_args: &config_args,
                per_tu_paths: &[],
                windows_aware: true,
            },
        )?;
        hasher.update(b"nvcc_version:");
        hasher.update(resolved.version_line.as_bytes());
        hasher.update(b"\n");
        hasher.update(b"host_version:");
        hasher.update(resolved.host_version_line.as_deref().unwrap_or("").as_bytes());
        hasher.update(b"\n");
        if let Some(tokens) = &resolved.resolved_tokens {
            hasher.update(b"dryrun_flags:");
            for tok in tokens {
                hasher.update(tok.as_bytes());
                hasher.update(b"\x1f");
            }
            hasher.update(b"\n");
        }

        // Compile mode (folded because e.g. `-c` vs a future `-ptx` share
        // the same source but produce different products — sccache nvcc.rs).
        hasher.update(b"mode:");
        hasher.update(format!("{:?}", parsed.mode).as_bytes());
        hasher.update(b"\n");

        // GPU codegen (sorted so gencode order doesn't perturb the key).
        let mut gpu = parsed.gpu_codegen.clone();
        gpu.sort();
        hasher.update(b"gpu_codegen:");
        for g in &gpu {
            hasher.update(g.as_bytes());
            hasher.update(b"\x1f");
        }
        hasher.update(b"\n");

        // Modeled codegen flags.
        if let Some(std) = &parsed.std {
            hasher.update(b"std:");
            hasher.update(std.as_bytes());
            hasher.update(b"\n");
        }
        if let Some(opt) = &parsed.optimization {
            hasher.update(b"opt:");
            hasher.update(opt.as_bytes());
            hasher.update(b"\n");
        }
        hasher.update(b"host_debug:");
        hasher.update(&[parsed.host_debug as u8]);
        hasher.update(b"\n");

        // Preprocessor defines / undefs affect macro expansion, which the
        // raw-content dependency hash below does not see — fold verbatim.
        hasher.update(b"defines:");
        for d in &parsed.defines {
            hasher.update(d.as_bytes());
            hasher.update(b"\x1f");
        }
        hasher.update(b"\n");
        hasher.update(b"undefines:");
        for u in &parsed.undefines {
            hasher.update(u.as_bytes());
            hasher.update(b"\x1f");
        }
        hasher.update(b"\n");

        // Forwarding flags (`-Xcompiler` etc.) — verbatim, sorted+deduped
        // so argv order and repeats don't perturb the key.
        let mut xflags: Vec<&String> = parsed.x_flags.iter().collect();
        xflags.sort();
        xflags.dedup();
        hasher.update(b"x_flags:");
        for x in xflags {
            hasher.update(x.as_bytes());
            hasher.update(b"\x1f");
        }
        hasher.update(b"\n");
        if let Some(ccbin) = &parsed.ccbin {
            // The host compiler *path* is machine-local, but its identity
            // matters; the host version_line already captures the binary,
            // so fold only the basename to stay portable.
            let name = Path::new(ccbin)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(ccbin);
            hasher.update(b"ccbin:");
            hasher.update(name.as_bytes());
            hasher.update(b"\n");
        }

        // dep-info shape: an object-only entry must not satisfy an
        // invocation that also expects a `.d` sidecar.
        hasher.update(b"depinfo:");
        if let Some(d) = parsed.depinfo.as_ref().filter(|d| d.emit) {
            hasher.update(b"1");
            hasher.update(&[d.include_system as u8]);
            hasher.update(b"\n");
        } else {
            hasher.update(b"0\n");
        }

        // User-declared extra flags actually present (issue #95 analogue).
        let extra_present: Vec<&String> = self
            .extra_allowlist_flags
            .iter()
            .filter(|f| parsed.rest.contains(f))
            .collect();
        if !extra_present.is_empty() {
            let mut extra = extra_present;
            extra.sort();
            extra.dedup();
            hasher.update(b"nvcc_extra_flags:");
            for f in extra {
                hasher.update(f.as_bytes());
                hasher.update(b"\x1f");
            }
            hasher.update(b"\n");
        }

        // The load-bearing input: the dependency closure. Hash the raw
        // content of the source plus every header `nvcc -M` reports. Raw
        // content (not preprocessed output) is what closes the
        // `__CUDA_ARCH__` unsoundness — host-only guarded code lives in
        // these files and is hashed regardless of preprocessing visibility.
        let closure = nvcc_dependency_closure(parsed)?;
        hasher.update(b"closure:");
        for file in &closure {
            let content_hash = ctx
                .file_hasher
                .hash(file)
                .with_context(|| format!("hashing dependency {}", file.display()))?;
            // Normalize the path so the same file at different build roots
            // folds identically; content hash is already path-independent.
            let normalized = normalize_path_for_key(file, &prefix_maps);
            hasher.update(normalized.as_bytes());
            hasher.update(b"\x1e");
            hasher.update(content_hash.as_bytes());
            hasher.update(b"\x1f");
        }
        hasher.update(b"\n");

        let key = hasher.finalize().to_hex().to_string();
        let trace_name = parsed
            .sources
            .first()
            .and_then(|s| s.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "nvcc".to_string());
        let key = crate::extra_inputs::apply_extra_inputs(
            key,
            parsed.sources.first().map(|p| p.as_path()),
            &trace_name,
            true,
            ctx.file_hasher,
        );
        let key = crate::cache_key::apply_key_salt(key, ctx.key_salt, &trace_name);
        Ok(key)
    }

    fn execute(&self, parsed: &NvccArgs) -> Result<CompileResult> {
        // Pre-clean read-only restored hardlinks so nvcc/host cc can
        // overwrite them in place (same rationale as the cc adapter).
        if let Some(obj) = parsed.object_output_path() {
            let _ = std::fs::remove_file(&obj);
        }
        if let Some(dep) = parsed.depinfo_output_path() {
            let _ = std::fs::remove_file(&dep);
        }

        crate::opcounts::record_compiler_run();
        let mut command = Command::new(&parsed.program);
        command.args(&parsed.rest);
        // Inject host `-ffile-prefix-map` (via -Xcompiler) so the object
        // doesn't embed clone-local build/source roots — the precondition
        // for sharing it via the remote cache.
        let prefix_maps = nvcc_prefix_maps(parsed);
        for flag in xcompiler_prefix_map_args(&prefix_maps) {
            command.arg(flag);
        }
        // Pin the same SOURCE_DATE_EPOCH so __DATE__/__TIME__ are stable
        // across builds (the key assumes it; the object must match).
        if let Some(epoch) = effective_source_date_epoch() {
            command.env("SOURCE_DATE_EPOCH", epoch);
        }
        let output = command
            .output()
            .with_context(|| format!("executing {}", parsed.program))?;
        let exit_code = output.status.code().unwrap_or(1);

        let artifacts = if exit_code == 0 && parsed.mode == NvccMode::Compile {
            match parsed.object_output_path() {
                Some(obj) if obj.exists() => {
                    let name = obj
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    let mut outputs = vec![(obj, name)];
                    if let Some(dep) = parsed.depinfo_output_path()
                        && dep.exists()
                    {
                        let name = dep
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        outputs.push((dep, name));
                    }
                    ArtifactSet::from_output_files(outputs, classify_by_filename)
                }
                _ => ArtifactSet::empty(),
            }
        } else {
            ArtifactSet::empty()
        };

        Ok(CompileResult {
            exit_code,
            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
            artifacts,
        })
    }

    fn classify_output(&self, _parsed: &NvccArgs, name: &str) -> ArtifactKind {
        classify_by_filename(name)
    }
}

/// Prefix maps for the nvcc invocation: cwd + source-dir roots collapsed
/// to stable sentinels. Reuses the cc adapter's normalization primitives.
/// Disabled by `KACHE_NVCC_PATH_NORMALIZE=0`.
fn nvcc_prefix_maps(parsed: &NvccArgs) -> Vec<CcPrefixMap> {
    if !nvcc_path_normalize_enabled() {
        return Vec::new();
    }
    let Ok(cwd) = std::env::current_dir() else {
        return Vec::new();
    };
    let cwd_abs = absolutize_path(&cwd, &cwd);
    let mut roots: Vec<(PathBuf, &'static str)> = Vec::new();
    if let Some(source) = parsed.sources.first() {
        let source_abs = absolutize_path(&cwd, source);
        let source_parent = source_abs
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| source_abs.clone());
        push_cwd_source_roots(&mut roots, &cwd_abs, &source_parent);
    } else {
        roots.push((cwd_abs, CC_BUILD_SENTINEL));
    }
    prefix_maps_from_roots(roots)
}

fn nvcc_path_normalize_enabled() -> bool {
    !matches!(
        std::env::var("KACHE_NVCC_PATH_NORMALIZE")
            .ok()
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase()),
        Some(ref v) if v == "0" || v == "false" || v == "off" || v == "no"
    )
}

/// The host `-ffile-prefix-map` flags, each wrapped in `-Xcompiler` so nvcc
/// forwards them to the host C++ compiler. Broadest map first (most
/// specific last) so the specific ones win, mirroring rustc/cc ordering.
fn xcompiler_prefix_map_args(prefix_maps: &[CcPrefixMap]) -> Vec<String> {
    prefix_maps
        .iter()
        .rev()
        .flat_map(|m| {
            [
                "-Xcompiler".to_string(),
                format!("-ffile-prefix-map={}={}", m.from, m.to),
            ]
        })
        .collect()
}

/// Normalize a path for folding into the key: absolutize against cwd, then
/// apply the prefix maps so the same file under different build roots folds
/// identically.
fn normalize_path_for_key(path: &Path, prefix_maps: &[CcPrefixMap]) -> String {
    let abs = std::env::current_dir()
        .map(|cwd| absolutize_path(&cwd, path))
        .unwrap_or_else(|_| path.to_path_buf());
    let bytes = apply_cc_prefix_maps_to_bytes(abs.to_string_lossy().into_owned().into_bytes(), prefix_maps);
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The source file plus every header `nvcc -M` reports — the dependency
/// closure whose raw contents key the compile.
///
/// Runs `nvcc -M <config args> <source>` and parses the make-style
/// dependency list. Bails (→ passthrough) if nvcc errors or lists nothing:
/// the real compile would fail too, and passthrough surfaces the real
/// diagnostic.
fn nvcc_dependency_closure(parsed: &NvccArgs) -> Result<Vec<PathBuf>> {
    crate::opcounts::record_preprocessor_run();
    // Build a dependency-only invocation: keep the config args (defines,
    // includes, arch — which govern which headers are reachable), drop the
    // compile-mode and output flags, force `-M`, and add the source.
    let mut args: Vec<String> = vec!["-M".to_string()];
    let mut iter = parsed.rest.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-c" | "--compile" | "-dc" | "-dw" | "-ptx" | "-cubin" | "-fatbin" | "-E" | "-M"
            | "-MM" | "-MD" | "-MMD" | "-MP" => {}
            "-o" | "--output-file" | "-MF" | "-MT" => {
                iter.next();
            }
            _ => args.push(arg.clone()),
        }
    }

    let output = Command::new(&parsed.program)
        .args(&args)
        .output()
        .with_context(|| format!("running nvcc dependency scan `{}`", parsed.program))?;
    if !output.status.success() {
        anyhow::bail!(
            "nvcc -M dependency scan exited {}",
            output
                .status
                .code()
                .map_or_else(|| "by signal".to_string(), |c| c.to_string())
        );
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    let files = parse_make_deps(&stdout);
    if files.is_empty() {
        anyhow::bail!("nvcc -M produced no dependency list");
    }
    Ok(files)
}

/// Parse a make-style dependency listing (`target: dep1 dep2 \`newline`
/// dep3 …`) into the list of prerequisite files. Skips the target (before
/// the first `:`) and line-continuation backslashes.
fn parse_make_deps(text: &str) -> Vec<PathBuf> {
    // Join line continuations, then split off the target before `:`.
    let joined = text.replace("\\\n", " ").replace("\\\r\n", " ");
    let mut files = Vec::new();
    for logical in joined.lines() {
        let rest = match logical.split_once(':') {
            Some((_target, deps)) => deps,
            None => logical,
        };
        for tok in rest.split_whitespace() {
            if tok == "\\" || tok.is_empty() {
                continue;
            }
            files.push(PathBuf::from(tok));
        }
    }
    // Deterministic order, deduped, so the key is stable regardless of the
    // order nvcc happened to emit deps.
    files.sort();
    files.dedup();
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| a.to_string()).collect()
    }

    fn parse(args: &[&str]) -> NvccArgs {
        NvccArgs::parse(&s(args)).unwrap()
    }

    #[test]
    fn recognizes_nvcc_names() {
        assert!(NvccCompiler::recognizes(&s(&["nvcc"])));
        assert!(NvccCompiler::recognizes(&s(&["/usr/local/cuda/bin/nvcc", "-c", "a.cu"])));
        assert!(NvccCompiler::recognizes(&s(&["nvcc.exe"])));
        assert_eq!(ADAPTER.id(), NVCC_ID);
    }

    #[test]
    fn recognizes_rejects_non_nvcc() {
        assert!(!NvccCompiler::recognizes(&s(&["gcc"])));
        assert!(!NvccCompiler::recognizes(&s(&["clang++"])));
        assert!(!NvccCompiler::recognizes(&s(&["nvcc-wrapper"])));
        assert!(!NvccCompiler::recognizes(&s(&[])));
    }

    #[test]
    fn parse_basic_compile() {
        let p = parse(&["nvcc", "-c", "kernel.cu", "-o", "kernel.o"]);
        assert_eq!(p.mode, NvccMode::Compile);
        assert_eq!(p.sources, vec![PathBuf::from("kernel.cu")]);
        assert_eq!(p.output, Some(PathBuf::from("kernel.o")));
        assert!(p.unknown_flags.is_empty());
    }

    #[test]
    fn parse_default_mode_is_link() {
        let p = parse(&["nvcc", "kernel.cu", "-o", "app"]);
        assert_eq!(p.mode, NvccMode::Link);
    }

    #[test]
    fn parse_gpu_codegen_and_arch() {
        let p = parse(&[
            "nvcc", "-c", "k.cu", "-arch=sm_80", "-gencode",
            "arch=compute_70,code=sm_70",
        ]);
        assert_eq!(p.gpu_codegen, vec!["sm_80", "arch=compute_70,code=sm_70"]);
        assert_eq!(p.cache_target_arch(), "sm_80");
    }

    #[test]
    fn parse_defines_attached_and_separate() {
        let p = parse(&["nvcc", "-c", "k.cu", "-DFOO=1", "-D", "BAR", "-UBAZ"]);
        assert_eq!(p.defines, vec!["FOO=1", "BAR"]);
        assert_eq!(p.undefines, vec!["BAZ"]);
    }

    #[test]
    fn parse_std_and_opt() {
        let p = parse(&["nvcc", "-c", "k.cu", "-std=c++17", "-O3"]);
        assert_eq!(p.std.as_deref(), Some("c++17"));
        assert_eq!(p.optimization.as_deref(), Some("-O3"));
    }

    #[test]
    fn parse_xcompiler_and_ccbin() {
        let p = parse(&[
            "nvcc", "-c", "k.cu", "-Xcompiler", "-fPIC", "-ccbin", "/usr/bin/g++",
        ]);
        assert_eq!(p.x_flags, vec!["-fPIC"]);
        assert_eq!(p.ccbin.as_deref(), Some("/usr/bin/g++"));
    }

    #[test]
    fn parse_depinfo() {
        let p = parse(&["nvcc", "-c", "k.cu", "-MMD", "-MF", "k.d"]);
        let d = p.depinfo.as_ref().unwrap();
        assert!(d.emit);
        assert!(!d.include_system);
        assert_eq!(d.output, Some(PathBuf::from("k.d")));
        assert_eq!(p.depinfo_output_path(), Some(PathBuf::from("k.d")));
    }

    #[test]
    fn parse_unknown_flag_collected() {
        let p = parse(&["nvcc", "-c", "k.cu", "--totally-made-up-flag"]);
        assert_eq!(p.unknown_flags, vec!["--totally-made-up-flag"]);
    }

    #[test]
    fn object_output_defaults_to_source_stem() {
        let p = parse(&["nvcc", "-c", "path/to/kernel.cu"]);
        assert_eq!(p.object_output_path(), Some(PathBuf::from("kernel.o")));
    }

    #[test]
    fn refuse_empty_for_single_source_compile() {
        let p = parse(&["nvcc", "-c", "k.cu", "-o", "k.o", "-arch=sm_80"]);
        assert!(p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_link_mode() {
        let p = parse(&["nvcc", "k.cu", "-o", "app"]);
        assert!(!p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_multi_source() {
        let p = parse(&["nvcc", "-c", "a.cu", "b.cu"]);
        assert!(!p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_device_debug() {
        let p = parse(&["nvcc", "-c", "k.cu", "-G"]);
        assert!(p.device_debug);
        assert!(!p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_native_arch() {
        let p = parse(&["nvcc", "-c", "k.cu", "-arch=native"]);
        assert!(!p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_rdc_and_device_compile() {
        assert!(!parse(&["nvcc", "-c", "k.cu", "-rdc=true"]).refuse_reasons(&[]).is_empty());
        assert!(!parse(&["nvcc", "-dc", "k.cu"]).refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn refuse_preprocess_and_dep_are_not_primary() {
        for mode_flag in ["-E", "-M", "-MM"] {
            let p = parse(&["nvcc", mode_flag, "k.cu"]);
            let reasons = p.refuse_reasons(&[]);
            assert!(matches!(reasons.first(), Some(RefuseReason::NotPrimary)), "{mode_flag}");
        }
    }

    #[test]
    fn refuse_unknown_flag_unless_allowlisted() {
        let p = parse(&["nvcc", "-c", "k.cu", "--weird-opt"]);
        assert!(!p.refuse_reasons(&[]).is_empty());
        // Opting the flag in clears the refusal.
        assert!(p.refuse_reasons(&["--weird-opt".to_string()]).is_empty());
    }

    #[test]
    fn parse_keep_refuses() {
        let p = parse(&["nvcc", "-c", "k.cu", "-keep"]);
        assert!(p.keep);
        assert!(!p.refuse_reasons(&[]).is_empty());
    }

    #[test]
    fn config_args_strips_per_tu_noise() {
        let p = parse(&["nvcc", "-c", "k.cu", "-o", "k.o", "-arch=sm_80", "-MF", "k.d"]);
        let cfg = p.config_args();
        assert!(cfg.contains(&"-arch=sm_80".to_string()));
        assert!(!cfg.contains(&"k.cu".to_string()));
        assert!(!cfg.contains(&"k.o".to_string()));
        assert!(!cfg.contains(&"k.d".to_string()));
    }

    #[test]
    fn classify_output_maps_object_and_depinfo() {
        let c = NvccCompiler::new();
        let p = parse(&["nvcc", "-c", "k.cu"]);
        assert_eq!(c.classify_output(&p, "k.o"), ArtifactKind::Object);
        assert_eq!(c.classify_output(&p, "k.d"), ArtifactKind::DepInfo);
    }

    #[test]
    fn parse_make_deps_extracts_prereqs() {
        let text = "k.o: k.cu \\\n  /usr/include/cuda.h \\\n  helper.cuh\n";
        let deps = parse_make_deps(text);
        assert_eq!(
            deps,
            vec![
                PathBuf::from("/usr/include/cuda.h"),
                PathBuf::from("helper.cuh"),
                PathBuf::from("k.cu"),
            ]
        );
    }
}
