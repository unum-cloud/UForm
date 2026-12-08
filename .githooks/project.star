# UForm's own checks, behind the settings the shared checks read.

settings(
    shared_sha256 = "ffb989aa6f512a828fae90806e0c7990cfeb3e1eaa05097c273f59420cf9bdbe",
    project_name = "UForm",
    project_namespace = "unum::uform",
    project_include_prefix = "uform",
    sibling_projects = ["numkong", "stringzilla", "usearch", "forkunion", "smashtable", "ucall", "ustore"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = [],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = ["lent", "lend", "lends", "lending", "lender", "borrow", "borrowed", "borrows", "borrowing", "loan", "lease"],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = [],
    # Names the word lists above let pass: spellings of the languages and libraries called, qualified as `fu::pool_t`
    # or ending in `*` for a prefix.
    identifier_words_exempt = ["borrow", "borrow_mut", "borrow_raw", "Borrow", "BorrowMut", "Borrowed", "BorrowedFd", "BorrowedHandle"],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Name prefixes of third-party APIs the code calls, whose abbreviations are not this project's to spell out.
    third_party_identifier_prefixes = ["Py"],
    rustfmt_command = "cargo +stable fmt",
    std_collections_baseline_paths = [],
    # The types of the static objects that predate the rule against them, as an alternation added lines may still name.
    static_objects_kept = ["gpu_runtime_t"],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = [],
    cmake_third_party_variables = ["EMSCRIPTEN_SYSTEM_PROCESSOR", "WASI_SDK_PATH", "WASI_SDK_PREFIX", "YYJSON_INSTALL", "FMT_MODULE", "CPACK_ARCHIVE_COMPONENT_INSTALL", "CPACK_COMPONENT_INCLUDE_TOPLEVEL_DIRECTORY", "CPACK_COMPONENTS_ALL", "CPACK_GENERATOR", "CPACK_PACKAGE_NAME", "CPACK_STRIP_FILES"],
    codegen_macro_prefix = "",
    # Its macro prefix, the headers that alone read the compiler's platform predefines, and the predefines beyond
    # the operating systems and compilers that its identity also answers.
    macro_prefix = "UFORM",
    identity_headers = ["c/uform/types.h"],
    platform_predefines_refused = [],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "fu::min_of or fu::max_of from types.hpp",
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "include/uform/utilities/vram_nvidia_schedule.cuh",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = ["NUMKONG", "STRINGZILLA"],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "st::vector or sz::string_t with their status verbs",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "uf",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/harness.hpp", "bench/harness.hpp"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include", "src", "src_stub"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = ["bench/core.cu", "test/base.cu", "test/contrastive.cu", "test/gradients.cu", "test/inference.cpp"],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/python/base.py", "test/python/conftest.py", "scripts/data/base.py", "scripts/data/conftest.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = ["CUDA", "ROCM", "METAL"],
    # Whether the Shared Bindings checks, which only the engines with SDK bindings carry, judge this repository.
    shared_bindings = True,
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "stamped", "path": "package.json", "text": "  \"version\": \"{version}\",", "prefix": "  \"version\": \""},
        {"kind": "stamped", "path": "Cargo.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "mojo/pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "contains", "path": "Package.swift", "text": "/releases/download/v{version}\""},
        {"kind": "line", "path": "c/uform/types.h", "text": "#define UFORM_VERSION_MAJOR {major}", "label": "c/uform/types.h:MAJOR"},
        {"kind": "line", "path": "c/uform/types.h", "text": "#define UFORM_VERSION_MINOR {minor}", "label": "c/uform/types.h:MINOR"},
        {"kind": "line", "path": "c/uform/types.h", "text": "#define UFORM_VERSION_PATCH {patch}", "label": "c/uform/types.h:PATCH"},
    ],
    # Paths no check judges: the selftest carries one violation per check by design, and the vendored
    # `c/<lib>/arrow_abi.h` and `python/dlpack.h` are Arrow's and DLPack's own text, kept verbatim.
    judging_exempt = [".githooks/selftest", ".githooks/*.star", "c/*/arrow_abi.h", "python/dlpack.h"],
    # Shared checks this hook narrows or never runs: its own tree checks leave out the Zig formatter, and the
    # void-cast check is re-registered below for the inputs its rule was written for.
    replaced_checks = ["zig_fmt_clean", "void_discards"],
)

# region UForm Rules

# The JavaScript and Python glue compiles as C11, where `[[maybe_unused]]` needs C23.
check("void_discards", paths = C_SOURCES, exclude = ["javascript/*.c", "python/*.c"], view = "code", **VOID_DISCARDS)
example(rejects = "void_discards", path = "c/probe.c", text = source_file("c/probe.c", "static void probe(int value) { (void)value; }\n"))
example(accepts = "void_discards", path = "javascript/probe.c", text = source_file("javascript/probe.c", "static void probe(int value) { (void)value; }\n"))

C_AND_CPP_SOURCES = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cxx", "*.cu", "*.cuh", "*.hip"]
CPP_FAMILY = ["*.hpp", "*.cpp", "*.cc", "*.cxx", "*.cu", "*.cuh", "*.hip"]
PROJECT_TREES = ["include", "src", "test", "tools", "bench"]
LIBRARY_UNITS = ["include/uform/*.hpp", "include/uform/*.cuh", "src/*.cuh", "src/*.hpp", "src/*.cu", "src/*.cpp", "src/*.hip"]
ENGINE_HEADERS = ["include/uform/*.hpp", "include/uform/*.cuh"]
C_COMMENT_EXTENSIONS = [".c", ".h", ".hpp", ".cpp", ".cc", ".cu", ".cuh", ".hip", ".metal", ".pml"]

# A line that opens with a comment marker or a preprocessor directive, which the code greps skip.
CODE_COMMENT = r"^\s*(#|//|/\*|\*( |/|$))"
PROSE_COMMENT = r"^\s*(//|/\*|\*( |/|$))"
DOUBLE_QUOTED = r'"([^"\\]|\\.)*"'
IDS_MISCASED = r"(^|[^A-Za-z0-9_.:])(id|ids|Id|Ids)([^A-Za-z0-9_(]|$)"

def _unquoted_hits(c, key, pattern):
    """The hits of `key` on added lines that `pattern` still matches once every double-quoted literal is dropped."""
    return [hit for hit in c.hits(key) if re.search(pattern, re.sub(DOUBLE_QUOTED, "", hit.text))]

def _line_hits(c, keys):
    """The first hit of any of the keys on each added line, in line order."""
    first = []
    for hit in c.hits(keys):
        if not first or first[-1].line != hit.line:
            first.append(hit)
    return first

def _speaks_c_comments(path):
    return any([path.endswith(extension) for extension in C_COMMENT_EXTENSIONS])

def _comment_free(lines):
    """Each line with its comments cut as the structural scans cut them, None for a line inside a block comment."""
    stripped = []
    in_comment = False
    for line in lines:
        if in_comment:
            closing = line.find("*/")
            if closing < 0:
                stripped.append(None)
                continue
            line = line[closing + 2:]
            in_comment = False
        line = re.sub(r"/\*([^*]|\*[^/])*\*/", " ", line)
        opening = line.find("/*")
        if opening >= 0:
            line = line[:opening]
            in_comment = True
        stripped.append(re.sub("//.*", "", line, 1))
    return stripped

def _ids_unquoted(text):
    text = re.sub("`[^`]*`", "", text)
    text = re.sub('"[^"]*"', "", text)
    return text.replace("->", " _arrow_")

def _ids_capitalized(c):
    miscased = []
    code = False
    for hit in _line_hits(c, ["code", "id"]):
        line = re.sub(r"https?://[^\s]*", "", hit.text)
        if re.search("@end(code|verbatim)", line):
            code = False
            continue
        if re.search("@(code|verbatim)", line):
            code = True
            continue
        if code:
            continue
        if not re.match(r"\s*(//|/\*|\*)", line):
            line = line[line.find("//"):] if "//" in line else ""
        if re.search(IDS_MISCASED, re.sub(r"@(p|c|a|ref|param|tparam)\s+[A-Za-z_][A-Za-z0-9_]*", "", _ids_unquoted(line))):
            miscased.append(hit)
    if not miscased:
        return []
    return [c.deny(miscased, "%s writes id or ids in a comment - the abbreviation is ID, plural IDs:" % c.path())]

check("ids_capitalized", _ids_capitalized, paths = C_AND_CPP_SOURCES + ["*.rs", "*.swift", "*.ts", "*.js"], view = "raw",
      patterns = {"code": "@(end)?(code|verbatim)", "id": "[Ii]d"})
example(rejects = "ids_capitalized", path = "include/uform/probe.h", text = source_file("include/uform/probe.h", r"""/** Reads the node id once. */
int probe(void);
"""))
example(accepts = "ids_capitalized", path = "include/uform/probe.h", text = source_file("include/uform/probe.h", r"""/** Reads the node ID once, as @c node_id spells it. */
int probe(int node_id);
"""))

def _ids_capitalized_prose(c):
    miscased = []
    fenced = False
    for hit in _line_hits(c, ["fence", "id"]):
        if c.has("fence", hit.line):
            fenced = not fenced
            continue
        if not fenced and not re.match(r"(    |\t)", hit.text) and re.search(IDS_MISCASED, _ids_unquoted(re.sub(r"https?://[^\s]*", "", hit.text))):
            miscased.append(hit)
    if not miscased:
        return []
    return [c.deny(miscased, "%s writes id or ids - the abbreviation is ID, plural IDs:" % c.path())]

check("ids_capitalized_prose", _ids_capitalized_prose, paths = ["*.md"], view = "raw", patterns = {"fence": r"^\s*```", "id": "[Ii]d"})
example(rejects = "ids_capitalized_prose", path = "docs/probe.md", text = source_file("docs/probe.md", r"""Each node carries an id.
"""))
example(accepts = "ids_capitalized_prose", path = "docs/probe.md", text = source_file("docs/probe.md", r"""Each node carries an ID, read through `node.id`.
"""))

def _blank_line_runs(c):
    if not c.added():
        return []
    runs = []
    fence = False
    previous = 0
    for line in c.hit_lines(["fence", "blank"]):
        if c.has("fence", line):
            fence = not fence
        elif not fence:
            if line == previous + 1:
                runs.append("%d: consecutive blank lines" % line)
            previous = line
    if not runs:
        return []
    return [c.deny(runs, "%s separates paragraphs with more than one blank line - Markdown needs exactly one:" % c.path())]

check("blank_line_runs", _blank_line_runs, paths = ["*.md"], view = "raw", when = "always",
      patterns = {"fence": "^(```|~~~)", "blank": r"^\s*$"})
example(rejects = "blank_line_runs", path = "docs/probe.md", text = source_file("docs/probe.md", r"""First paragraph.


Second paragraph.
"""))
example(accepts = "blank_line_runs", path = "docs/probe.md", text = source_file("docs/probe.md", r"""First paragraph.

```sh
echo one


echo two
```
"""))

def _region_lengths(c):
    short = []
    opened = {}
    names = {}
    depth = 0
    for hit in c.hits(["open", "close"], scope = "file"):
        if c.has("open", hit.line):
            depth += 1
            opened[depth] = hit.line
            names[depth] = hit.text
        elif depth:
            if hit.line - opened[depth] - 1 < 30 and (c.is_added(opened[depth]) or c.is_added(hit.line)):
                short.append("line %d: %s" % (opened[depth], names[depth]))
            depth -= 1
    if not short:
        return []
    return [c.deny(short, "%s has a #pragma region shorter than 30 lines - fold it into its neighbour:" % c.path())]

check("region_lengths", _region_lengths, paths = C_AND_CPP_SOURCES, view = "raw",
      patterns = {"open": r"^\s*#pragma\s+region", "close": r"^\s*#pragma\s+endregion"})
example(rejects = "region_lengths", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#pragma region Probes

inline int probe() { return 0; }

#pragma endregion Probes
"""))
example(accepts = "region_lengths", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""/** Folds into its neighbour rather than opening a region of its own. */
inline int probe() { return 0; }
"""))

def _rust_modules(c):
    if not c.added():
        return []
    inline = []
    testing = 0
    for hit in c.hits(["test", "remap", "module"], scope = "file"):
        if c.has("test", hit.line):
            testing = hit.line
            continue
        if c.has("remap", hit.line):
            inline.append("line %d: #[path] remap" % hit.line)
        if c.has("module", hit.line):
            name = re.sub(r"\s*\{.*", "", re.sub(r".*mod\s+", "", hit.text, 1), 1)
            if not (name == "tests" and testing == hit.line - 1):
                inline.append("line %d: inline mod %s" % (hit.line, name))
    if not inline:
        return []
    return [c.deny(inline, "%s declares a module no file backs - move its items to the file root or into their own file:" % c.path())]

check("rust_modules", _rust_modules, paths = ["*.rs"], view = "raw", when = "always", patterns = {
    "test": r"^\s*#\[cfg\(test\)\]",
    "remap": r"^\s*#\[path\s*=",
    "module": r"^\s*(pub(\([a-z]+\))?\s+)?mod\s+[A-Za-z_][A-Za-z0-9_]*\s*\{",
})
example(rejects = "rust_modules", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""mod probe {}
"""))
example(accepts = "rust_modules", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn probe() {}

#[cfg(test)]
mod tests {}
"""))

def _verb_field_order(c):
    misordered = []
    commenting = False
    opened = 0
    count = 0
    names = {}
    types = {}
    output = {}
    for number, raw in enumerate(c.lines(), 1):
        line = re.sub(r"/\*.*\*/", "", raw, 1)
        if "/*" in line:
            commenting = True
        if commenting:
            if "*/" in line:
                commenting = False
            continue
        if re.match(r"typedef struct uform_[a-z0-9_]+_t \{", line):
            opened = number
            count = 0
            continue
        if opened and re.match(r"\} uform_[a-z0-9_]+_t;", line):
            fields = line.split()
            name = re.sub(";$", "", fields[1] if len(fields) > 1 else "", 1)
            arena = 0
            for field in range(1, count + 1):
                if names[field] == "arena" and types[field] == "uform_arena_t":
                    arena = field
            if arena:
                block = arena
                for _ in range(arena):
                    if block > 1 and output[block - 1]:
                        block -= 1
                    else:
                        break
                for field in range(1, count + 1):
                    if output[field] and field < block:
                        misordered.append("line %d: %s.%s lands apart from the outputs before arena" % (opened, name, names[field]))
                    if field > arena and (output[field] or names[field] == "scalar"):
                        misordered.append("line %d: %s.%s follows arena" % (opened, name, names[field]))
                    if field < arena and names[field].startswith("outputs_"):
                        misordered.append("line %d: %s.%s precedes arena" % (opened, name, names[field]))
            opened = 0
            continue
        if opened and re.search(r";\s*$", line):
            text = re.sub(r"^\s+", "", re.sub(r";\s*$", "", line, 1), 1)
            field_name = re.sub(r".*[\s*]", "", text, 1)
            field_type = re.sub(r"[\s*]+$", "", re.sub(r"[A-Za-z0-9_]+$", "", text, 1), 1)
            pointer = re.search(r"\*\s*[A-Za-z0-9_]+$", text) != None
            count += 1
            names[count] = field_name
            types[count] = field_type
            output[count] = pointer and (field_type.endswith("_view_t") or field_type == "size_t" or
                                         re.search(r"\*\*\s*[A-Za-z0-9_]+$", text) != None)
    if not misordered:
        return []
    return [c.deny(misordered, "%s orders a verb's fields out of reads, writes, arena, knobs and observers:" % c.path())]

check("verb_field_order", _verb_field_order, paths = ["c/uform/*.h"], view = "raw")
example(rejects = "verb_field_order", path = "c/uform/probe.h", text = source_file("c/uform/probe.h", r"""typedef struct uform_probe_t {
    uform_arena_t arena;
    uform_f32_view_t *results;
} uform_probe_t;
"""))
example(accepts = "verb_field_order", path = "c/uform/probe.h", text = source_file("c/uform/probe.h", r"""typedef struct uform_probe_t {
    uform_f32_view_t *results;
    uform_arena_t arena;
} uform_probe_t;
"""))

SUBSTRING_ASSERTION = (r"pytest\.raises\([^)]*match=|[" + "\"'" + r"] in (repr|str)\(|(repr|str)\([^)]*\)\.(startswith|endswith)\(|" +
                       r"\.to_string\(\)\.(contains|starts_with|ends_with)\(|\.message\.(contains|starts_with|ends_with)\(")

check("substring_assertions", paths = ["*.py", "*.pyi", "*.rs"], view = "raw", patterns = {"fragment": SUBSTRING_ASSERTION},
      message = "{path} asserts on a fragment of a repr or a message - compare the whole value, its fields, or the exception:")
example(rejects = "substring_assertions", path = "python/probe.py", text = source_file("python/probe.py", r"""import pytest


def probe():
    raise ValueError("bad")


def test_probe():
    with pytest.raises(ValueError, match="bad"):
        probe()
"""))
example(accepts = "substring_assertions", path = "python/probe.py", text = source_file("python/probe.py", r"""import pytest


def probe():
    raise ValueError("bad")


def test_probe():
    with pytest.raises(ValueError):
        probe()
"""))

check("doxygen_in_line_comments", paths = C_AND_CPP_SOURCES, view = "raw",
      patterns = {"comment": r"(^|[^:])//[^/!]", "tag": r"//[^/!].*\s@(brief|param|tparam|returns?|ref|see|note|c|p|b)\b"},
      message = "{path} uses a Doxygen command in a // comment, which Doxygen never parses - quote code in backticks:")
example(rejects = "doxygen_in_line_comments", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(int count) {
    // Reads @p count entries.
    return count;
}
"""))
example(accepts = "doxygen_in_line_comments", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(int count) {
    // Reads `count` entries.
    return count;
}
"""))

check("doxygen_trailers", paths = C_AND_CPP_SOURCES, view = "raw", patterns = {"trailer": "//!"},
      message = "{path} documents with a //! trailer - write /** ... */ above a member, or // after a statement:")
example(rejects = "doxygen_trailers", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""static int probe_value = 0; //! The value.
"""))
example(accepts = "doxygen_trailers", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""static int probe_value = 0; // Reset by every call.
"""))

check("qualified_namespace", paths = CPP_FAMILY, view = "raw", unless = ["note", "alias", "foreign"], patterns = {
    "spelled": "unum::uform::",
    "note": r"^\s*(\*|//|/\*)",
    "alias": r"namespace [a-z]+ = unum::uform(::[a-z_]+)*;|(using )?namespace unum::uform(::[a-z_]+)*( \{|;)$|^\} // namespace unum::uform",
    "foreign": r"struct (std|fmt)::[A-Za-z_]+<([^<>]*, *)?unum::uform::|using type = typename unum::uform::",
}, message = "{path} spells unum::uform:: in full - the name is already in scope through the `uu` / `ue` / `ut` / `ul` / `um` aliases,\n" +
             "            a `using` directive, or the enclosing namespace; only a std::formatter<unum::uform::...> earns it:")
example(rejects = "qualified_namespace", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(unum::uform::utilities::status_t status) { return 0; }
"""))
example(accepts = "qualified_namespace", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""namespace util = unum::uform::utilities;
inline int probe(util::status_t status) { return 0; }
"""))

OPENED_NAMESPACE = r"(^|[^A-Za-z0-9_])namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{"

def _opened_namespace(text):
    """The name an `OPENED_NAMESPACE` match opens, `<anonymous>` for none."""
    name = re.sub(r"\s*\{$", "", re.sub(r"^.*namespace\s*", "", text, 1), 1)
    return "<anonymous>" if name == "" else name

def _top_level_namespaces(lines):
    """The namespaces a C++ source opens at file scope as `[line, name]`, reading past comments, literals and directives."""
    found = []
    continued = False
    state = ""
    depth = 0
    for number, line in enumerate(lines, 1):
        if continued:
            continued = line.endswith("\\")
            continue
        code = ""
        skip = False
        for index in range(len(line)):
            if skip:
                skip = False
                continue
            character = line[index]
            pair = line[index:index + 2]
            if state == "block":
                if pair == "*/":
                    state = ""
                    skip = True
                continue
            if state != "":
                if character == "\\":
                    skip = True
                elif character == state:
                    state = ""
                continue
            if pair == "//":
                break
            if pair == "/*":
                state = "block"
                skip = True
                continue
            if character == '"' or character == "'":
                state = character
                continue
            code += character
        if state != "block":
            state = ""
        if re.match(r"\s*#", code):
            continued = line.endswith("\\")
            continue
        if depth == 0:
            match = re.search(OPENED_NAMESPACE, code)
            if match:
                found.append([number, _opened_namespace(match.group(0))])
        depth += code.count("{") - code.count("}")
    return found

def _namespace_directories(c):
    if not c.added():
        return []
    path = c.path()
    directory = path.rpartition("/")[0] if "/" in path else "."
    allowed = ["unum", "uform", "ashvardanian", "numkong", "stringzilla", "forkunion"]
    allowed += re.sub("^(c|src|include/uform)/", "", directory, 1).replace("/", "\n").split()
    misplaced = []
    for hit in c.hits("namespace", scope = "file"):
        opened = re.sub(r"\s*\{.*", "", re.sub(r"^\s*namespace\s*", "", hit.text, 1), 1)
        if opened == "":
            misplaced.append("line %d: a nameless namespace" % hit.line)
            continue
        for name in opened.replace(":", "\n").split():
            if not name in allowed:
                misplaced.append("line %d: namespace %s" % (hit.line, name))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s opens a namespace no directory backs - use the directory's namespace, and `static` for file-local helpers:" % c.path())]

check("namespace_directories", _namespace_directories, paths = C_AND_CPP_SOURCES, view = "raw", when = "always",
      patterns = {"namespace": r"^\s*namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{"})
example(rejects = "namespace_directories", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""namespace stub {
inline int probe() { return 0; }
} // namespace stub
"""))
example(accepts = "namespace_directories", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""namespace unum::uform {
inline int probe() { return 0; }
} // namespace unum::uform
"""))

def _namespace_reopened(c):
    if not c.added():
        return []
    # A name the comment-blanked lines open only once, the lexer below can never see reopened.
    names = [_opened_namespace(hit.text[hit.start:hit.end]) for hit in c.hits("namespace", scope = "file")]
    if not [name for index, name in enumerate(names) if name in names[:index]]:
        return []
    lines = c.lines()
    namespaces = _top_level_namespaces(lines)
    if not namespaces:
        return []
    opened = {}
    reopening = {}
    for entry in namespaces:
        if entry[1] in opened:
            reopening[entry[0]] = entry[1]
        opened[entry[1]] = True
    reopened = []
    last = ""
    for line in sorted(reopening.keys()):
        foreign = False
        closer = "} // namespace " + reopening[line]
        for gap in range(line - 1, 0, -1):
            if lines[gap - 1] == closer:
                break
            if re.match(r"struct (fmt|std)::[a-z_]+<", lines[gap - 1]):
                foreign = True
        if not foreign:
            reopened.append("%s:%d: reopens namespace %s" % (c.path(), line, reopening[line]))
            last = reopening[line]
    if not reopened:
        return []
    return [c.deny(reopened, "%s reopens namespace %s - keep includes in the preamble and open each namespace once:" % (c.path(), last))]

check("namespace_reopened", _namespace_reopened, paths = C_AND_CPP_SOURCES, view = "code", when = "always",
      patterns = {"namespace": OPENED_NAMESPACE})
example(rejects = "namespace_reopened", path = "test/probe.hpp", text = source_file("test/probe.hpp", r"""namespace unum::uform::test {
int first;
} // namespace unum::uform::test

namespace unum::uform::test {
int second;
} // namespace unum::uform::test
"""))
example(accepts = "namespace_reopened", path = "test/probe.hpp", text = source_file("test/probe.hpp", r"""namespace unum::uform::test {
int first;
int second;
} // namespace unum::uform::test
"""))

def _without_raw_strings(line):
    """Collapses each `R"delimiter(...)delimiter"` literal to `""`, as the hook's `sed` backreference does."""
    output = ""
    rest = line
    for _ in range(len(line) + 1):
        found = None
        search_from = 0
        for _ in range(len(rest) + 1):
            start = rest.find('R"', search_from)
            if start < 0:
                break
            delimiter = re.match("[A-Za-z_]*", rest[start + 2:]).group(0)
            opening = start + 2 + len(delimiter)
            if rest[opening:opening + 1] == "(":
                closing = rest.rfind(")" + delimiter + '"', opening + 1)
                if closing >= 0:
                    found = [start, closing + len(delimiter) + 2]
                    break
            search_from = start + 1
        if found == None:
            break
        output += rest[:found[0]] + '""'
        rest = rest[found[1]:]
    return output + rest

def _template_suffixed(line):
    return (re.search(r"(^|[^A-Za-z0-9_])(class|struct|union|using)\s+[A-Za-z_][A-Za-z0-9_]*_(gt|at)([^A-Za-z0-9_]|$)", line) != None or
            re.search(r"[A-Za-z0-9_>*&]\s+[A-Za-z_][A-Za-z0-9_]*_(gt|at)\s*[(=]", line) != None)

def _suffixed_template_names(c):
    suffixed = []
    pending = False
    lines = c.lines(view = "code")
    for number in c.added():
        line = re.sub('"[^"]*"', '""', _without_raw_strings(lines[number - 1] if number <= len(lines) else ""))
        if re.match(r"\s*template\s*<", line):
            if _template_suffixed(line):
                suffixed.append(line)
            else:
                pending = True
            continue
        if pending and re.match(r"\s*requires", line):
            continue
        if pending and _template_suffixed(line):
            suffixed.append(line)
        pending = False
    if not suffixed:
        return []
    return [c.deny(suffixed, "%s names a template with a _gt or _at suffix - write `template <typename value_type_> struct humanized`:" % c.path())]

# Only a `_gt` or `_at` name is ever reported, so the walk over every added line runs only past one.
check("suffixed_template_names", _suffixed_template_names, paths = CPP_FAMILY, view = "code", patterns = {"suffix": "_(gt|at)"})
example(rejects = "suffixed_template_names", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""template <typename value_type_>
struct humanized_gt {};
"""))
example(accepts = "suffixed_template_names", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""template <typename value_type_>
struct humanized {};
"""))

DATA_MEMBER = r"\s*[A-Za-z_][A-Za-z0-9_:<>,*& ]*[\s*&]+[A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\])?\s*(=[^;]*|\{[^}]*\})?;\s*$"
DATA_MEMBER_TAIL = r"\s*(\[[^\]]*\])?\s*(=[^;]*|\{[^}]*\})?;\s*$"

def _private_member_underscores(c):
    if not c.hits("private", scope = "file"):
        return []
    members = []
    kind = {}
    access = {}
    depth = 0
    statement = ""
    lines = c.lines()
    for number, line in enumerate(_comment_free(lines), 1):
        if line == None:
            continue
        record = kind.get(depth, "") == "record"
        if record and re.match(r"\s*(public|protected|private)\s*:", line):
            access[depth] = re.search("(public|protected|private)", line).group(0)
        elif (record and access.get(depth, "") != "public" and c.is_added(number) and re.match(DATA_MEMBER, line) and
              not re.match(r"\s*(using|typedef|friend|return|static\s+constexpr|enum|class|struct)\s", line) and not "(" in line):
            name = re.sub(r".*[\s*&]", "", re.sub(DATA_MEMBER_TAIL, "", line, 1), 1)
            if not name.endswith("_") and not name.endswith("_k"):
                members.append("line %d: %s" % (number, lines[number - 1]))
        statement = statement + " " + line
        for index in range(len(line)):
            character = line[index]
            if character == "{":
                depth += 1
                head = statement
                match = re.search(r"template\s*<.*>\s*(struct|class|union)\s", head)
                if match:
                    keyword = re.sub(r".*>\s*", "", match.group(0), 1)
                    head = head[:match.start()] + keyword + head[match.end():]
                if kind.get(depth - 1, "") == "code":
                    kind[depth] = "code"
                elif re.search("(^|[^A-Za-z0-9_])class([^A-Za-z0-9_]|$)", head):
                    kind[depth] = "record"
                    access[depth] = "private"
                elif re.search("(^|[^A-Za-z0-9_])(struct|union)([^A-Za-z0-9_]|$)", head):
                    kind[depth] = "record"
                    access[depth] = "public"
                elif re.search("(^|[^A-Za-z0-9_])(namespace|extern)([^A-Za-z0-9_]|$)", statement):
                    kind[depth] = "namespace"
                else:
                    kind[depth] = "code"
                statement = ""
            elif character == "}":
                if depth > 0:
                    kind.pop(depth, None)
                    access.pop(depth, None)
                    depth -= 1
                statement = ""
            elif character == ";":
                statement = ""
    if not members:
        return []
    return [c.deny(members, "%s declares a private or protected data member without a trailing underscore - write `size_`:" % c.path())]

# A finding is an added declaration, so it holds `;`, inside a class or past a private or protected label.
check("private_member_underscores", _private_member_underscores, paths = CPP_FAMILY, view = "raw",
      patterns = {"declaration": ";", "private": r"(^|[^A-Za-z0-9_])(class|private|protected)([^A-Za-z0-9_]|$)"})
example(rejects = "private_member_underscores", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""class probe_t {
    int count;
};
"""))
example(accepts = "private_member_underscores", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""class probe_t {
    int count_;
};
struct probe_view_t {
    int count;
};
"""))

check("budget_writers", paths = LIBRARY_UNITS, exclude = ["src/train/base.cu", "src/train/datasets.cu", "src/train.cpp"], view = "raw",
      patterns = {"writer": r"\.max_(segments|bags)_per_gpu\s*=[^=]"},
      message = "{path} writes a segment or bag budget - derive it through `batch_capacity` in src/train/base.cu:")
example(rejects = "budget_writers", path = "src/probe.cu", text = source_file("src/probe.cu", r"""void probe(config_t &config) noexcept { config.max_segments_per_gpu = 4; }
"""))
example(accepts = "budget_writers", path = "src/probe.cu", text = source_file("src/probe.cu", r"""bool probe(config_t const &config) noexcept { return config.max_segments_per_gpu == 4; }
"""))

check("trailing_returns", paths = C_AND_CPP_SOURCES, view = "raw", unless = ["lambda"], patterns = {
    "arrow": r"^\s*((static|inline|constexpr|friend)\s+)*auto\s+[A-Za-z_].*->\s|^\s*->\s",
    "lambda": r"\[[^\]]*\]\s*\(|requires|concept",
}, message = "{path} declares a trailing return type - write `status_t insert(key_t key)`,\n" +
             "            not `auto insert(key_t key) -> status_t`:")
example(rejects = "trailing_returns", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""auto probe(int key) -> int;
"""))
example(accepts = "trailing_returns", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""int probe(int key);
inline int twice(int key) { return [](int value) -> int { return value * 2; }(key); }
"""))

check("hand_ceils", paths = C_AND_CPP_SOURCES, view = "raw", unless = ["helper"],
      patterns = {"ceiling": r"\([^()]+\+[^()]+-\s*1\s*\)\s*/", "helper": "divide_round_up|round_up_to_multiple"},
      message = "{path} hand-rolls a ceiling division - write divide_round_up(value, divisor) from uform/utilities/types.hpp:")
example(rejects = "hand_ceils", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(int count) { return (count + 16 - 1) / 16; }
"""))
example(accepts = "hand_ceils", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline std::size_t probe(std::size_t count) { return divide_round_up(count, 16); }
"""))

check("c_limit_macros", paths = CPP_FAMILY, view = "prose", unless = ["note"], patterns = {
    "macro": r"\b(INFINITY|NAN|HUGE_VALF?|SIZE_MAX|PTRDIFF_(MAX|MIN)|U?INT(8|16|32|64)?_(MAX|MIN)|U?L?LONG_(MAX|MIN)|(FLT|DBL)_(MAX|MIN|EPSILON))\b",
    "note": CODE_COMMENT,
}, message = "{path} spells a C limit macro - write std::numeric_limits<type>::lowest(), (std::numeric_limits<type>::max)(),\n" +
             "            quiet_NaN() or infinity():")
example(rejects = "c_limit_macros", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline std::size_t probe() { return SIZE_MAX; }
"""))
example(accepts = "c_limit_macros", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline std::size_t probe() { return (std::numeric_limits<std::size_t>::max)(); }
"""))

def _utilities_layering(c):
    reaching = c.hits("reach", scope = "file") if c.added() else []
    if not reaching:
        return []
    return [c.deny(reaching, "%s reaches above utilities - a utility includes or embeds only utilities, never an encoder, loader, media or train header:" % c.path())]

check("utilities_layering", _utilities_layering, paths = ["include/uform/utilities/*"], view = "raw", when = "always",
      patterns = {"reach": r'^\s*#\s*(include|embed)\s*[<"]uform/(encoder|loaders|media|train)/'})
example(rejects = "utilities_layering", path = "include/uform/utilities/probe.hpp", text = source_file("include/uform/utilities/probe.hpp", r"""#include "uform/encoder/types.hpp"
"""))
example(accepts = "utilities_layering", path = "include/uform/utilities/probe.hpp", text = source_file("include/uform/utilities/probe.hpp", r"""#include "uform/utilities/types.hpp"
"""))

check("spelled_byte_spans", paths = CPP_FAMILY, view = "raw", unless = ["alias"],
      patterns = {"span": "std::span<(std::byte|byte_t|b8_t)( const)?>", "alias": "using bytes_(span|view)_t ="},
      message = "{path} spells out a byte span - use bytes_span_t / bytes_view_t from uform/utilities/types.hpp:")
example(rejects = "spelled_byte_spans", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(std::span<std::byte> bytes);
"""))
example(accepts = "spelled_byte_spans", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(bytes_span_t bytes);
"""))

LIBC_MATH_NAMES = ("sqrt|cbrt|pow|exp|exp2|expm1|log|log2|log10|log1p|sin|cos|tan|asin|acos|atan|atan2|sinh|cosh|tanh|asinh|acosh|atanh|" +
                   "hypot|fabs|fmod|remainder|floor|ceil|trunc|lround|llround|nearbyint|rint|fma|fmin|fmax|fdim|copysign|ldexp|frexp|" +
                   "modf|scalbn|ilogb|logb|erf|erfc|tgamma|lgamma")

def _bare_libc_math(c):
    bare = []
    for hit in c.hits("call"):
        code = re.sub("//.*$", "", hit.text, 1)
        if (not c.has("note", hit.line) and re.search(r"(^|[^A-Za-z0-9_:.>]|(^|[^A-Za-z0-9_])::)(" + LIBC_MATH_NAMES + r")\s*\(", code) and
            not re.search(r"\b(void|auto|bool|float|double|[a-z0-9_]+_t)\s+(" + LIBC_MATH_NAMES + r")\s*\(", code)):
            bare.append(hit)
    if not bare:
        return []
    return [c.deny(bare, "%s calls a C math function bare - spell it std::sqrt(x) or std::atan2(y, x):" % c.path())]

check("bare_libc_math", _bare_libc_math, paths = CPP_FAMILY, view = "prose", unless = ["note"],
      patterns = {"call": "(" + LIBC_MATH_NAMES + r")\s*\(", "note": CODE_COMMENT})
example(rejects = "bare_libc_math", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline float probe(float value) { return sqrt(value); }
"""))
example(accepts = "bare_libc_math", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline float probe(float value) { return std::sqrt(value) + kernel.exp(value); }
"""))

def _expected_bindings(c):
    bound = [hit for hit in c.hits("participle") if not c.has("note", hit.line) and not c.has("conversion", hit.line) and not c.has("status", hit.line)]
    bound += [hit for hit in c.hits("suffixed") if not c.has("note", hit.line)]
    if not bound:
        return []
    return [c.deny(bound, "%s binds an expected as [payload, participle] - the status half is `status` or `<verb>_status`:" % c.path())]

check("expected_bindings", _expected_bindings, paths = C_AND_CPP_SOURCES, view = "raw", unless = ["note", "conversion", "status"], patterns = {
    "participle": r"auto( const)?&? \[[a-z_]+, [a-z_]+\] =",
    "suffixed": r"auto( const)?&? \[[a-z_]+_status, ",
    "note": PROSE_COMMENT,
    "conversion": r"\b(from_chars|to_chars|format_to_n)\(",
    "status": r"auto( const)?&? \[[a-z_]+, (status|[a-z]+(_[a-z]+)*_status)\] =",
})
example(rejects = "expected_bindings", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { auto [value, inserted] = insert(); }
"""))
example(accepts = "expected_bindings", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { auto [value, insert_status] = insert(); }
"""))

check("printf", paths = CPP_FAMILY, view = "code", patterns = {"print": r"(^|[^A-Za-z0-9_])((f|s|sn)?printf|puts)\s*\("},
      message = "{path} prints through the C stdio family - write fmt::println(\"{} rows\", count):")
example(rejects = "printf", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { printf("probe\n"); }
"""))
example(accepts = "printf", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { fmt::println("probe"); }
"""))

check("partial_prints", paths = CPP_FAMILY, view = "raw", unless = ["newline", "redraw"],
      patterns = {"print": r"fmt::print\(", "newline": r'\\n"', "redraw": r'fmt::print\("\\r'},
      message = "{path} prints half a line - fold it into one fmt::println, with fmt::styled or fmt::join:")
example(rejects = "partial_prints", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { fmt::print("probe"); }
"""))
example(accepts = "partial_prints", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() { fmt::print("probe\n"); fmt::print("\rprobe"); }
"""))

check("stl_streams", paths = CPP_FAMILY, view = "raw",
      patterns = {"stream": r"std::[a-z_]*stream|std::(cout|cerr|cin|clog|endl)\b|#\s*include\s*<(iostream|sstream|fstream|ostream|istream|iomanip)>"},
      message = "{path} uses C++ iostreams - print through fmt::, read files through C stdio or mmap:")
example(rejects = "stl_streams", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#include <iostream>
"""))
example(accepts = "stl_streams", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#include <fmt/core.h>
"""))

LIBC_UNQUALIFIED = (r"(^|[^:.>A-Za-z0-9_])(sqrtf|cbrtf|expf|exp2f|expm1f|logf|log2f|log10f|log1pf|powf|fabsf|floorf|ceilf|roundf|truncf|" +
                    r"fmodf|fminf|fmaxf|hypotf|sinf|cosf|tanf|tanhf|atan2f|erff|ldexpf|frexpf|nextafterf|abs|labs|llabs|memmove|memset|" +
                    r"memcmp|memchr|strlen|strcmp|strncmp|strchr|strrchr|strstr|strtol|strtoll|strtoul|strtoull|strtof|strtod|atoi|atol|" +
                    r"atof|getenv|qsort|bsearch|malloc|calloc|realloc|free)\s*\(")

def _calls_libc_unqualified(line):
    rest = line
    for _ in range(len(line) + 1):
        match = re.search(LIBC_UNQUALIFIED, rest)
        if match == None:
            return False
        start = match.start()
        lead = "" if re.match("[A-Za-z]", rest[start:start + 1]) else rest[:start + 1]
        rest = rest[match.end():]
        lead = re.sub(r"[\s*&]+$", "", lead, 1)
        word = re.search("[A-Za-z0-9_]+$", lead)
        word = word.group(0) if word else ""
        if lead.endswith(">") or (word != "" and not re.fullmatch("return|else|do|case|co_return|co_yield|co_await", word)):
            continue
        return True
    return False

def _libc_qualified(c):
    calls = [hit for hit in c.hits("call") if _calls_libc_unqualified(re.sub(DOUBLE_QUOTED, "", hit.text))]
    if not calls:
        return []
    return [c.deny(calls, "%s calls the C library unqualified - write `1.0f / std::sqrt(f32_t {head_dim})`, whose float\n" % c.path() +
                          "            overload replaces sqrtf, and std::memcpy or std::strtoull for the rest:")]

check("libc_qualified", _libc_qualified, paths = CPP_FAMILY, view = "code", patterns = {"call": LIBC_UNQUALIFIED})
example(rejects = "libc_qualified", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(char *target, char const *source) { memmove(target, source, 4); }
"""))
example(accepts = "libc_qualified", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(char *target, char const *source) { std::memmove(target, source, 4); }
"""))

def _flat_subscript(line):
    rest = line
    for _ in range(len(line) + 1):
        match = re.search(r"\[[^\]\[]*\]", rest)
        if match == None:
            return False
        inside = re.sub(r"\+\+|\+=", "", match.group(0)[1:-1])
        rest = rest[match.end():]
        if re.search(r"[A-Za-z0-9_)]\s*\*\s*[A-Za-z0-9_(]", inside) and "+" in inside:
            return True
    return False

def _flat_subscripts(c):
    flat = [hit for hit in c.hits("subscript") if _flat_subscript(re.sub(DOUBLE_QUOTED, "", hit.text))]
    if not flat:
        return []
    return [c.deny(flat, "%s addresses a tensor through flat arithmetic - index its rank-2 or rank-3 view,\n" % c.path() +
                         "            `f32r2_view_t const rows {data, tokens, hidden};` then `rows[token, channel]`:")]

check("flat_subscripts", _flat_subscripts, paths = CPP_FAMILY, view = "code", patterns = {"subscript": r"\[[^\]\[]*\]"})
example(rejects = "flat_subscripts", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline float probe(float const *values, int row, int columns, int column) { return values[row * columns + column]; }
"""))
example(accepts = "flat_subscripts", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline float probe(matrix_view_t values, int row, int column) { return values[row, column]; }
"""))

check("call_slicing", paths = CPP_FAMILY, view = "code", patterns = {"slice": r"[\]_A-Za-z0-9)]\s*\((nk::range\s*\(|nk::all\b|nk::slice\b)"},
      message = "{path} slices a view through call syntax - write the subscript,\n" +
                "            `rows[nk::range(0, live), nk::slice]`:")
example(rejects = "call_slicing", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline auto probe(matrix_view_t rows) { return rows(nk::range(0, 4), nk::slice); }
"""))
example(accepts = "call_slicing", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline auto probe(matrix_view_t rows) { return rows[nk::range(0, 4), nk::slice]; }
"""))

check("widened_accumulation", paths = ["test/*.cpp", "test/*.hpp", "test/*.cu", "test/*.cuh", "bench/*.cpp", "bench/*.cu"],
      exclude = ["test/harness.hpp"], view = "code", patterns = {"sum": r"\+=", "widen": r"__bfloat162float\s*\(|__half2float\s*\("},
      message = "{path} accumulates hand-widened BFloat16 - widen once with nk::cast, then reduce with\n" +
                "            nk::dot, nk::dots_unpacked or nk::reduce_moments:")
example(rejects = "widened_accumulation", path = "test/probe.cu", text = source_file("test/probe.cu", r"""void test_probe(__nv_bfloat16 const *values, float *total) { *total += __bfloat162float(values[0]); }
"""))
example(accepts = "widened_accumulation", path = "test/probe.cu", text = source_file("test/probe.cu", r"""void test_probe(nk::vector_span<bf16_t> values, float *total) { *total = nk::reduce_moments(values).sum; }
"""))

RANGE_OPENER = r"(\{|(span|string_view|_view_t|_span_t)(<.*>)?( const)?( [a-z_]+)? *\() *$"
RANGE_EXPRESSION = r"[A-Za-z_][A-Za-z0-9_.()>\-]*"
RANGE_EXTENT = r"(\.|->)(size\(\)|numel\(\)|extent\(0\)) *[})]"

def _rebuilds_range(line):
    """Whether a range is rebuilt from the same expression's data and size, the hook's `\\6` backreference."""
    for separator in [".", "->"]:
        marker = separator + "data(),"
        search_from = 0
        for _ in range(len(line) + 1):
            at = line.find(marker, search_from)
            if at < 0:
                break
            search_from = at + 1
            after = at + len(marker)
            for _ in range(len(line)):
                if line[after:after + 1] != " ":
                    break
                after += 1
            tail = line[after:]
            for start in range(at):
                expression = line[start:at]
                if not tail.startswith(expression) or not re.fullmatch(RANGE_EXPRESSION, expression):
                    continue
                if re.match(RANGE_EXTENT, tail[len(expression):]) and re.search(RANGE_OPENER, line[:start]):
                    return True
    return False

def _range_reconstruction(c):
    rebuilt = [hit for hit in c.hits("data") if _rebuilds_range(hit.text)]
    if not rebuilt:
        return []
    return [c.deny(rebuilt, "%s rebuilds a range from its own .data()/.size() - pass the range itself,\n" % c.path() +
                            "            or add the missing accessor or conversion:")]

check("range_reconstruction", _range_reconstruction, paths = CPP_FAMILY, view = "raw", patterns = {"data": r"data\(\),"})
example(rejects = "range_reconstruction", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(span_t values) { consume(std::span<int const>(values.data(), values.size())); }
"""))
example(accepts = "range_reconstruction", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(span_t values) { consume(values); }
"""))

check("data_null_probe", paths = CPP_FAMILY, view = "raw", patterns = {"probe": r"![A-Za-z_][A-Za-z0-9_.]*\.data\(\)|\.data\(\) *== *nullptr"},
      message = "{path} probes emptiness through .data() - write `if (values.empty())`:")
example(rejects = "data_null_probe", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline bool probe(span_t values) { return !values.data(); }
"""))
example(accepts = "data_null_probe", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline bool probe(span_t values) { return values.empty(); }
"""))

check("call_chained_call", paths = CPP_FAMILY, view = "raw", unless = ["operator"],
      patterns = {"chained": r"[A-Za-z0-9_>]\(\)\(", "operator": r"operator\(\)\("},
      message = "{path} calls a call result - slice an owning tensor directly, or name the first result:")
example(rejects = "call_chained_call", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(tensor_t values) { values.view()(range, slice); }
"""))
example(accepts = "call_chained_call", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(tensor_t values) { values(range, slice); }
"""))

check("call_chained_subscript", paths = CPP_FAMILY, view = "code", patterns = {"chained": r"[A-Za-z0-9_>]\([^()]*\)\["},
      message = "{path} subscripts a call result - write matrix(row, column) or results[index],\n" +
                "            never results.data()[index]:")
example(rejects = "call_chained_subscript", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(matrix_t matrix) { return matrix.entry(0)[1]; }
"""))
example(accepts = "call_chained_subscript", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(matrix_t matrix, int *owner) { return matrix(0, 1) + (*owner)[1]; }
"""))

# The hook greps a comment-blanked copy it writes only for C-commented paths, so a `.cxx` file finds none.
check("call_value_unwrap", paths = CPP_FAMILY, exclude = ["*.cxx"], view = "code", patterns = {"value": r"\)\.value_?\b([^(]|$)"},
      message = "{path} unwraps a call result with .value_ - bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(text_t text) { return parse(text).value_; }
"""))
example(accepts = "call_value_unwrap", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, "The parsed value stays an int, so callers read it as one"); return value; }
"""))

check("expected_local_binding", paths = CPP_FAMILY, exclude = ["*.cxx"], view = "code", unless = ["keyword"], patterns = {
    "declared": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
    "keyword": r"^\s*(return|using|typedef|template)\b",
}, message = "{path} declares an expected<...> local - bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    util::expected<matrix_t> made = matrix_t::make(2, 3);
"""))
example(rejects = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    expected<refine_report_t> const healed = heal_(shard_plans_);
"""))
example(rejects = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    sz::expected<text_t> joined {text_t::make("a")};
"""))
example(accepts = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    auto [matrix, status] = matrix_t::make(2, 3);
"""))
example(accepts = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""expected<index_t> make(config_t const &config) noexcept;
"""))
example(accepts = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;
"""))
example(accepts = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};
"""))

check("iterator_laundering", paths = C_AND_CPP_SOURCES, view = "raw", patterns = {"laundered": r"&\*[A-Za-z_]"},
      message = "{path} launders an iterator through &* - write `values.data() + offset`, or address the element:")
example(rejects = "iterator_laundering", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int *probe(iterator_t first) { return &*first; }
"""))
example(accepts = "iterator_laundering", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int *probe(span_t values, int offset) { return values.data() + offset; }
"""))

THROWING = r"\bthrow\b|noexcept\s*\(\s*false\s*\)"

def _in_house_never_throws(c):
    throwing = [hit for hit in _unquoted_hits(c, "throw", THROWING) if not c.has("note", hit.line)]
    if not throwing:
        return []
    return [c.deny(throwing, "%s throws in library code - answer a status_t or an expected, since every C verb above it is noexcept:" % c.path())]

check("in_house_never_throws", _in_house_never_throws, paths = LIBRARY_UNITS, view = "code", unless = ["note"],
      patterns = {"throw": THROWING, "note": PROSE_COMMENT})
example(rejects = "in_house_never_throws", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe() noexcept { throw 1; }
"""))
example(accepts = "in_house_never_throws", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe() noexcept { return status_t::success_k; }
"""))

def _in_house_noexcept(c):
    missing = []
    head = ""
    first = 0
    touched = False
    marked = False
    for number, raw in enumerate(c.lines(), 1):
        if "vendor-boundary" in raw:
            marked = True
        line = re.sub(r"\s*//.*$", "", raw, 1)
        if re.match(r"\s*(/\*|\*|#|$)", line) or re.match(r"\s*((public|private|protected|default)\s*:|case )", line):
            head = ""
            first = 0
            touched = False
            marked = False
            continue
        if not first:
            first = number
        if c.is_added(number):
            touched = True
        opened = line
        if re.search(r"\) ?(const )?\{.*\}\s*;?\s*$", opened):
            opened = re.sub(r"\{.*$", "{", opened, 1)
        head = head + " " + opened
        if not re.search(r"\{\s*$", opened):
            if re.search(r"[;}]\s*$", line) and head.count("(") - head.count(")") <= 0:
                head = ""
                first = 0
                touched = False
                marked = False
            continue
        text = re.sub("^ ", "", re.sub(r"\s+", " ", head), 1)
        defines = re.search(r"\)( const)?( ->[^{]*)? \{$", text) != None or re.search(r"\) : [^{]*\{$", text) != None
        control = (re.search(r"^(if|else|for|while|switch|catch|do|return|\}|[a-z_]+_foreach ?\()", text) != None or
                   re.search(r"(^| )(if|for|while|switch) \(", text) != None)
        skipped = re.search(r"\[[^\]]*\] ?\(|= ?\[|(^| )(struct|class|union|enum|namespace|extern|concept|requires|__global__) |(^|[ *&])uform_[a-z_]+\(", text) != None
        if touched and defines and not control and not skipped and not marked and not "noexcept" in text:
            missing.append("%d: %s" % (first, text))
        head = ""
        first = 0
        touched = False
        marked = False
    if not missing:
        return []
    return [c.deny(missing, "%s defines a library function without noexcept - the library never throws:" % c.path())]

check("in_house_noexcept", _in_house_noexcept, paths = LIBRARY_UNITS, view = "raw")
example(rejects = "in_house_noexcept", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(int value) { return value ? status_t::success_k : status_t::failure_k; }
"""))

check("gcc_atomics", paths = CPP_FAMILY, exclude = ["test/*", "bench/*"], view = "raw",
      patterns = {"builtin": "__atomic_[a-z_]+|__builtin_[a-z_]+|__ATOMIC_[A-Z_]+"},
      message = "{path} uses a GCC atomic builtin - write atomic_ref_type_ {word}.load(std::memory_order_acquire)\n" +
                "            through the class's fu atomic reference, naming the memory order at every access:")
example(rejects = "gcc_atomics", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(int *word) { return __atomic_load_n(word, __ATOMIC_ACQUIRE); }
"""))
example(rejects = "gcc_atomics", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe() noexcept { __builtin_trap(); }
"""))
example(accepts = "gcc_atomics", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int probe(int *word) { return atomic_ref_t {*word}.load(std::memory_order_acquire); }
"""))
example(accepts = "gcc_atomics", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline void probe() noexcept { __builtin_trap(); }
"""))
example(accepts = "gcc_atomics", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""struct probe_run_t {
    std::atomic<std::size_t> failed_checks {0};
};
"""))

check("host_threads", paths = ["*.cu", "*.cuh", "*.hip"], view = "raw", patterns = {"thread": r"\bstd::(thread|jthread|async)\b|#include\s*<thread>|\bpthread_"},
      message = "{path} spawns host threads in a GPU backend - orchestrate devices with per-device\n" +
                "            non-blocking CUstream + CUevent from one host thread:")
example(rejects = "host_threads", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""inline void probe() { std::thread worker; }
"""))
example(accepts = "host_threads", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""inline void probe(cudaStream_t stream, cudaEvent_t event) { cudaStreamWaitEvent(stream, event); }
"""))

DERIVED = (r"(^|[^A-Za-z0-9_])(struct|class)\s+((alignas\([^)]*\)|\[\[[^\]]*\]\])\s+)*[A-Za-z_][A-Za-z0-9_]*(<[^;{]*>)?(\s+final)?\s*:([^:]|$)|" +
           r"^\s*:\s*(public|protected|private|virtual)\s")

def _inheritance_and_locks(c):
    verdicts = []
    derived = [hit for hit in _unquoted_hits(c, "derived", DERIVED) if not c.has("enum", hit.line)]
    if derived:
        verdicts.append(c.deny(derived, "%s derives one type from another in library code - hold the shared part as a member:" % c.path()))
    locks = c.hits("lock")
    if locks:
        verdicts.append(c.deny(locks, "%s locks through the standard library in library code - take the ForkUnion lock or waiter the caller passes:" % c.path()))
    return verdicts

check("inheritance_and_locks", _inheritance_and_locks, paths = LIBRARY_UNITS, view = "code", unless = ["enum"], patterns = {
    "derived": DERIVED,
    "lock": r"\bstd::(lock_guard|unique_lock|shared_lock|scoped_lock|condition_variable[a-z_]*)\b|#\s*include\s*<(thread|condition_variable)>",
    "enum": r"(^|[^A-Za-z0-9_])enum\s+(class|struct)\s",
})
example(rejects = "inheritance_and_locks", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""struct probe_t : shared_t {};
"""))
example(accepts = "inheritance_and_locks", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""enum class probe_kind_t : int { first_k, second_k };
struct probe_t {
    shared_t shared_;
};
"""))

check("standard_atomics", paths = CPP_FAMILY, exclude = ["test/*", "bench/*"], view = "code",
      patterns = {"atomic": r"\bstd::atomic(_ref|_flag)?\b|#\s*include\s*<atomic>|\.notify_(all|one)\s*\("},
      message = "{path} uses a standard atomic - take the class's fu atomic reference and wait through its waiter:")
example(rejects = "standard_atomics", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""inline void probe() noexcept { std::atomic<int> word; }
"""))
example(accepts = "standard_atomics", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""inline void probe(int &word) noexcept { atomic_ref_t {word}.store(1, std::memory_order_release); }
"""))

def _numkong_dispatch(c):
    path = c.path()
    calls = []
    if not path.startswith("test/"):
        calls += [hit for hit in c.hits("serial") if not c.has("alias", hit.line)]
    if path.startswith("include/") or path.startswith("src/"):
        calls += c.hits("best")
    if not calls:
        return []
    return [c.deny(calls, "%s calls a serial or dispatching NumKong kernel - name the class kit's kernel instead:" % c.path())]

check("numkong_dispatch", _numkong_dispatch, paths = CPP_FAMILY, view = "code", unless = ["alias"], patterns = {
    "serial": r"\bnk_[a-z0-9_]+_serial\s*\(|\bnk_[a-z0-9]+_to_[a-z0-9]+_serial\b",
    "best": r"\bnk_[a-z0-9_]+_best\s*\(",
    "alias": r"static constexpr auto [a-z0-9_]+ = nk_[a-z0-9_]+_serial;",
})
example(rejects = "numkong_dispatch", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe(float const *a, float const *b, float *result) noexcept { nk_dot_f32_serial(a, b, 4, result); }
"""))
example(accepts = "numkong_dispatch", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe(kit_t const &kit, float const *a, float const *b, float *result) noexcept { kit.dot(a, b, 4, result); }
"""))

POINTER_ELEMENT = r"(std::)?(u?int[0-9]+_t|[uif][0-9]+_t|bf16_t|b8_t|e[0-9]m[0-9]_t|size_t|byte|float|double|int|unsigned|nk_[a-z0-9]+_t)"
POINTER_MEMBER = (r"\s*((static|inline|constexpr)\s+)*(const\s+)?[A-Za-z_][A-Za-z0-9_:]*(<[^;()]*>)?(\s+const)?\s*\*\s*(const\s+)?" +
                  r"[A-Za-z_][A-Za-z0-9_]*\s*(=[^;]*|\{[^}]*\})?;\s*$")
COUNT_MEMBER = r"\s*[A-Za-z_][A-Za-z0-9_:<>, ]*\s+[a-z_]*(count|size|length|bytes|stride)[a-z_]*\s*(=[^;]*|\{[^}]*\})?;"
POINTER_COUNT_PAIR = r"[(,]\s*[A-Za-z_][A-Za-z0-9_:<>]*(\s+const)?\s*\*\s*[A-Za-z_][A-Za-z0-9_]*\s*,\s*(std::)?(size_t|nk_size_t)\s+[A-Za-z_]"

def _element_pointer(text):
    text = re.sub(r"^\s*((static|inline|constexpr)\s+)*(const\s+)?", "", text, 1)
    text = re.sub(r"(\s+const)?\s*\*.*", "", text, 1)
    return re.fullmatch(POINTER_ELEMENT, text) != None

def _pointer_count_members(c):
    pointers = []
    kind = {}
    pending = {}
    counted = {}
    depth = 0
    statement = ""
    lines = c.lines()
    for number, line in enumerate(_comment_free(lines), 1):
        if line == None:
            continue
        raw = lines[number - 1]
        record = kind.get(depth, "") == "record"
        if record and not re.match(r"\s*using\s", line) and re.match(COUNT_MEMBER, line):
            counted[depth] = True
        if c.is_added(number) and not re.search("(vendor|device)-boundary", raw):
            if (record and re.match(POINTER_MEMBER, line) and not re.match(r"\s*(const\s+)?(void|char)(\s+const)?\s*\*", line) and
                not re.match(r"\s*(return|delete|using|typedef|friend|case|goto)\s", line) and _element_pointer(line)):
                pending[depth] = pending.get(depth, []) + ["line %d: %s" % (number, raw)]
            elif (re.search(POINTER_COUNT_PAIR, line) and not re.search(r"void(\s+const)?\s*\*\s*(tower|state)\s*,", line) and
                  not re.search(r"(using\s+[A-Za-z_][A-Za-z0-9_]*\s*=|typedef)[^;]*\(\*", statement + " " + line)):
                pointers.append("line %d: %s" % (number, raw))
        statement = statement + " " + line
        for index in range(len(line)):
            character = line[index]
            if character == "{":
                depth += 1
                if kind.get(depth - 1, "") == "code":
                    kind[depth] = "code"
                elif re.search(r"(^|[^A-Za-z0-9_])(struct|class|union)\s+(alignas\([^)]*\)\s+)?uform_[a-z0-9_]+_handle_t([^A-Za-z0-9_]|$)", statement):
                    kind[depth] = "handle"
                elif (re.search("(^|[^A-Za-z0-9_])(struct|class|union)([^A-Za-z0-9_]|$)", statement) and
                      not re.search("(^|[^A-Za-z0-9_])enum([^A-Za-z0-9_]|$)", statement)):
                    kind[depth] = "record"
                elif re.search("(^|[^A-Za-z0-9_])(namespace|extern)([^A-Za-z0-9_]|$)", statement):
                    kind[depth] = "namespace"
                else:
                    kind[depth] = "code"
                statement = ""
            elif character == "}":
                if depth > 0:
                    if counted.get(depth, False):
                        pointers += pending.get(depth, [])
                    kind.pop(depth, None)
                    pending.pop(depth, None)
                    counted.pop(depth, None)
                    depth -= 1
                statement = ""
            elif character == ";":
                statement = ""
    if not pointers:
        return []
    return [c.deny(pointers, "%s passes a range as a raw pointer - hold or take a std::span, a NumKong view or a tape_view:" % c.path())]

check("pointer_count_members", _pointer_count_members, paths = LIBRARY_UNITS, view = "raw", patterns = {"pointer": r"\*"})
example(rejects = "pointer_count_members", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""struct probe_t {
    float *values;
    std::size_t count;
};
"""))
example(accepts = "pointer_count_members", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""struct probe_t {
    span_t<float> values;
};
"""))

SLEEPING = r"(^|[^A-Za-z0-9_])(nanosleep|usleep|sleep|sched_yield)\s*\(|\bsleep_(for|until)\b|\bstd::this_thread\b"

def _library_sleeps(c):
    sleeps = _unquoted_hits(c, "sleep", SLEEPING)
    if not sleeps:
        return []
    return [c.deny(sleeps, "%s sleeps or yields in an engine - wait through the waiter or pause src/ passes:" % c.path())]

check("library_sleeps", _library_sleeps, paths = ENGINE_HEADERS, view = "code", patterns = {"sleep": SLEEPING})
example(rejects = "library_sleeps", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""inline void probe() noexcept { std::this_thread::yield(); }
"""))
example(accepts = "library_sleeps", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""inline void probe(int const &word) noexcept { waiter_t::wait(&word, 0); }
"""))

def _forkunion_pools_in_engines(c):
    pools = c.hits("pool")
    if c.path() != "include/uform/utilities/ram_device.hpp":
        pools = c.hits(["pool", "abi"])
    if not pools:
        return []
    return [c.deny(pools, "%s names a ForkUnion pool or the C ABI - dispatch on the pool_view_t that utilities/ram_device.hpp hands out:" % c.path())]

check("forkunion_pools_in_engines", _forkunion_pools_in_engines, paths = ENGINE_HEADERS, view = "code", patterns = {
    "pool": r'#\s*include\s*[<"](forkunion\.hpp|forkunion/flat\.hpp)[>"]|\bfu::(flat_pool_t|basic_pool|machine_topology_t|thread_in_domain_t)\b',
    "abi": r'#\s*include\s*[<"]forkunion/forkunion\.h[>"]',
})
example(rejects = "forkunion_pools_in_engines", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""#include <forkunion.hpp>
"""))
example(accepts = "forkunion_pools_in_engines", path = "include/uform/probe.hpp", text = source_file("include/uform/probe.hpp", r"""inline void probe(pool_view_t pool) noexcept { pool.run(); }
"""))

check("cuda_raw_atomics", paths = ["*.cu", "*.cuh"], view = "code",
      patterns = {"atomic": r"(^|[^A-Za-z0-9_])atomic(Add|Sub|Or|And|Xor|CAS|Exch|Min|Max|Inc|Dec)(_block|_system)?\("},
      message = "{path} calls a CUDA atomic intrinsic - write cuda::atomic_ref<u32_t, cuda::thread_scope_device> {word}\n" +
                "            .fetch_add(1, cuda::std::memory_order_relaxed), naming the order at every access:")
example(rejects = "cuda_raw_atomics", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""__device__ void probe(unsigned *word) { atomicAdd(word, 1u); }
"""))
example(accepts = "cuda_raw_atomics", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""__device__ void probe(unsigned *word) { cuda_atomic_ref<unsigned> {*word}.fetch_add(1u, relaxed_k); }
"""))

check("vendor_neutral", view = "raw", patterns = {"vendor": "(^|[^A-Za-z0-9_])(cuda|hip|metal)_[A-Za-z0-9_]"},
      paths = ["include/uform/encoder/tower.hpp", "include/uform/encoder/vram_tower.hpp", "include/uform/encoder/entries.hpp",
               "src/encoder_punned.hpp", "src/encoder_specializations.hpp", "src/encode.cpp", "src/encode.hpp", "src/encode_media.cpp",
               "src/model.cpp"],
      message = "{path} is shared by every GPU vendor - its symbols say vram_*, and a vendor's calls stay in its own kits:")
example(rejects = "vendor_neutral", path = "include/uform/encoder/vram_tower.hpp", text = source_file("include/uform/encoder/vram_tower.hpp", r"""inline void probe() noexcept { cuda_synchronize(); }
"""))
example(accepts = "vendor_neutral", path = "include/uform/encoder/vram_tower.hpp", text = source_file("include/uform/encoder/vram_tower.hpp", r"""inline void probe() noexcept { vram_synchronize(); }
"""))

check("residency_branches", paths = ["src/encode.cpp", "src/encode.hpp", "src/encode_media.cpp", "src/model.cpp"], view = "raw",
      patterns = {"branch": "(holds_alternative|get_if)<(ram|vram)_model|vendored_residency_t::vram_|uform_gpu_vendor_[a-z]+_k|device_kind_t::|gpu_vendor_t::|(^|[^A-Za-z0-9_])vendor_k"},
      message = "{path} branches a C verb on residency or vendor - the face serves the verb or answers unsupported_k:")
example(rejects = "residency_branches", path = "src/encode.cpp", text = source_file("src/encode.cpp", r"""bool probe(model_t const &model) noexcept { return std::holds_alternative<vram_model_t>(model); }
"""))
example(accepts = "residency_branches", path = "src/encode.cpp", text = source_file("src/encode.cpp", r"""status_t probe(model_t &model) noexcept { return model.encode(); }
"""))

def _tower_isolation(c):
    if not c.added():
        return []
    name = c.path().rpartition("/")[2]
    vendor = re.fullmatch(r"vram_([a-z]+_)?(nvidia|amd|apple)([_.].*)?", name)
    vendor = vendor.group(2) if vendor else ""
    reached = r"vram_([a-z]+_)?(nvidia|amd|apple)[_.]"
    shared = '"uform/utilities/'
    if name.startswith("ram_"):
        reached = "vram_"
        shared = "^$"
    kept = "vram_([a-z]+_)?" + (vendor if vendor != "" else "none") + "[_.]|" + shared
    crossing = [hit for hit in c.hits("include", scope = "file")
                if re.search(r'^\s*#\s*(include|embed)\s*"([^"]*/)?' + reached, hit.text) and not re.search(kept, hit.text)]
    if not crossing:
        return []
    return [c.deny(crossing, "%s reaches into another tower - towers include only their own vendor, shared headers none, and the\n" % c.path() +
                             "            host tower no device one:")]

check("tower_isolation", _tower_isolation, paths = ["include/uform/encoder/*", "src/encoder/*"], view = "raw", when = "always",
      patterns = {"include": r'^\s*#\s*(include|embed)\s*"'})
example(rejects = "tower_isolation", path = "include/uform/encoder/vram_nvidia_tower.hpp", text = source_file("include/uform/encoder/vram_nvidia_tower.hpp", r"""#include "uform/encoder/vram_amd_tower.hpp"
"""))
example(accepts = "tower_isolation", path = "include/uform/encoder/vram_nvidia_tower.hpp", text = source_file("include/uform/encoder/vram_nvidia_tower.hpp", r"""#include "uform/encoder/vram_nvidia_kernels.cuh"
"""))

def _mesh_isolation(c):
    reaching = [hit for hit in c.hits("include", scope = "file") if not c.has("mesh", hit.line)] if c.added() else []
    if not reaching:
        return []
    return [c.deny(reaching, "%s is part of the mesh, which includes only system headers, the host-only utilities types and files,\n" % c.path() +
                             "            the CUDA driver and allocators in uform/utilities/vram_nvidia_{device,memory}.hpp, the schedule and the\n" +
                             "            other mesh files:")]

check("mesh_isolation", _mesh_isolation, view = "raw", when = "always",
      paths = ["include/uform/utilities/mesh.hpp", "include/uform/utilities/multimem_*", "include/uform/utilities/infiniband_*",
               "src/utilities/multimem_*", "src/utilities/infiniband_*"],
      patterns = {
          "include": r'^\s*#\s*(include|embed)\s*"',
          "mesh": r'"uform/(utilities/(types\.hpp|array\.hpp|blocking_files\.hpp|safetensors_format\.hpp|vram_nvidia_(device|memory)\.hpp|vram_nvidia_schedule\.cuh|mesh\.hpp|multimem_[^"]+|infiniband_[^"]+))"',
      })
example(rejects = "mesh_isolation", path = "include/uform/utilities/mesh.hpp", text = source_file("include/uform/utilities/mesh.hpp", r"""#include "uform/utilities/ram_device.hpp"
"""))
example(accepts = "mesh_isolation", path = "include/uform/utilities/mesh.hpp", text = source_file("include/uform/utilities/mesh.hpp", r"""#include "uform/utilities/types.hpp"
"""))

CONST_WRITES = r"\bmutable\b|\bconst_cast\b"

def _mutable_and_const_cast(c):
    hits = [hit for hit in _unquoted_hits(c, "cast", CONST_WRITES) if not c.has("star", hit.line)]
    if not hits:
        return []
    return [c.deny(hits, "%s writes through const - make the member that locks or writes non-const, and pass the\n" % c.path() +
                         "            writer the tensor's mutable span rather than casting the const one:")]

check("mutable_and_const_cast", _mutable_and_const_cast, paths = CPP_FAMILY, view = "code", unless = ["star"],
      patterns = {"cast": CONST_WRITES, "star": r"^\s*\*(\s|/|$)"})
example(rejects = "mutable_and_const_cast", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline int &probe(int const &value) { return const_cast<int &>(value); }
"""))
example(accepts = "mutable_and_const_cast", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""/** Takes the mutable span rather than reaching for const_cast. */
inline int &probe(int &value) { return value; }
"""))
example(accepts = "mutable_and_const_cast", path = "tools/probe.hpp", head = source_file("tools/probe.hpp", "int settled(void);\n"),
        text = source_file("tools/probe.hpp", "int settled(void);\n").replace(" *  The case under test follows.", " *  The case under test follows, and never needs a const_cast."))

def _preprocessor_nesting(c):
    tangled = []
    pending = ""
    pending_line = 0
    guarded = 0
    level = 0
    opened_any = False
    chain = {}
    holds = {}
    inner_chain = {}
    touched = {}
    for hit in c.hits("directive", scope = "file"):
        number = hit.line
        line = hit.text
        if pending != "" and all([c.has("blank", between) for between in range(pending_line + 1, number)]):
            fields = [field for field in re.split("[ \t]+", line) if field != ""]
            if fields[0] == "#define" and len(fields) > 1 and fields[1] == pending:
                guarded = 1
        pending = ""
        directive = re.sub(r"^\s*#\s*", "", line, 1)
        keyword = re.sub("[^a-z].*$", "", directive, 1)
        if re.fullmatch("if(def|ndef)?", keyword):
            level += 1
            chain[level] = False
            holds[level] = False
            inner_chain[level] = False
            touched[level] = c.is_added(number)
            if level == 1 and keyword == "ifndef" and not opened_any:
                pending = re.sub(r"\s.*$", "", re.sub(r"^ifndef\s+", "", directive, 1), 1)
                pending_line = number
            opened_any = True
            if level > 1:
                holds[level - 1] = True
            if level - guarded > 2 and touched[level]:
                tangled.append("line %d: opens a third conditional level - fold two conditions into one line" % number)
            continue
        if keyword == "elif" and level:
            chain[level] = True
            if c.is_added(number):
                touched[level] = True
            continue
        if keyword == "else" and level:
            if c.is_added(number):
                touched[level] = True
            continue
        if keyword == "endif" and level:
            if c.is_added(number):
                touched[level] = True
            is_guard = level == 1 and guarded
            if not is_guard and touched[level] and chain[level] and inner_chain[level]:
                tangled.append("line %d: closes an #elif chain that holds another #elif chain" % number)
            if not is_guard and touched[level] and holds[level] and not re.search(r"//\s*[^\s]", line):
                tangled.append("line %d: closes a conditional that holds another - name it: #endif // <condition>" % number)
            if level > 1:
                if chain[level]:
                    inner_chain[level - 1] = True
                if touched[level]:
                    touched[level - 1] = True
            if is_guard:
                guarded = 0
            level -= 1
    if not tangled:
        return []
    return [c.deny(tangled, "%s tangles its preprocessor conditionals - two levels at most, no #elif chain inside another,\n" % c.path() +
                            "            and an #endif closing a nested pair names its condition:")]

# Every finding needs an added directive, and the guard's `#define` must follow its `#ifndef` past blank lines only.
check("preprocessor_nesting", _preprocessor_nesting, paths = C_AND_CPP_SOURCES, view = "raw", unless = ["blank"],
      patterns = {"directive": r"^\s*#", "blank": r"^[ \t]*$"})
example(rejects = "preprocessor_nesting", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#if PROBE_FIRST
#if PROBE_SECOND
#if PROBE_THIRD
inline int probe() { return 3; }
#endif // PROBE_THIRD
#endif // PROBE_SECOND
#endif // PROBE_FIRST
"""))
example(accepts = "preprocessor_nesting", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#if PROBE_FIRST
#if PROBE_SECOND
inline int probe() { return 2; }
#endif
#endif // PROBE_FIRST
"""))

REQUIRES_NAME = r"[A-Za-z_][A-Za-z0-9_:]*(<[^()&|]*>)?"

def _requires_clauses(c):
    verdicts = []
    negated = c.hits("negated")
    if negated:
        verdicts.append(c.deny(negated, "%s opens a requires-clause with a negation - leave the fallback unconstrained, name the\n" % c.path() +
                                        "            alternative as a concept of its own, or branch with if constexpr:"))
    wrapped = c.hits("wrapped")
    if wrapped:
        verdicts.append(c.deny(wrapped, "%s wraps plain names in parentheses - write `requires concept<type_> && other<type_>`:" % c.path()))
    return verdicts

check("requires_clauses", _requires_clauses, paths = CPP_FAMILY, view = "raw", patterns = {
    "negated": r"^[^/*]*requires\s*\(\s*!",
    "wrapped": r"^[^/*]*requires\s*\(\s*" + REQUIRES_NAME + r"(\s*(&&|\|\|)\s*" + REQUIRES_NAME + r")*\s*\)\s*$",
})
example(rejects = "requires_clauses", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""template <typename type_>
    requires (!bounded<type_>)
struct probe {};
"""))
example(accepts = "requires_clauses", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""template <typename type_>
    requires bounded<type_> && other<type_>
struct probe {};
"""))

check("cpython_format_shortcuts", paths = ["python/*.c", "python/*.h"], view = "code",
      patterns = {"shortcut": r"\b(Py_BuildValue|PyArg_Parse[A-Za-z]*|PyArg_UnpackTuple)\s*\("},
      message = "{path} calls a format-string shortcut of the C API - walk the arguments by hand and build results with\n" +
                "            PyDict_New / PyLong_FromSize_t and uform_py_dict_steal_item:")
example(rejects = "cpython_format_shortcuts", path = "python/probe.c", text = source_file("python/probe.c", r"""static int probe(PyObject *arguments, int *value) { return PyArg_ParseTuple(arguments, "i", value); }
"""))
example(accepts = "cpython_format_shortcuts", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyObject *probe(PyObject *const *arguments, Py_ssize_t count) { return PyLong_FromSize_t(count); }
"""))

check("python_version_probe", paths = ["*.py", "*.pyi"], view = "raw", patterns = {"version": r"sys\.version[^_]"},
      message = "{path} parses `sys.version`, a human-readable string - use `sys.version_info` for\n" +
                "            comparisons or `platform.python_version()` for display:")
example(rejects = "python_version_probe", path = "python/probe.py", text = source_file("python/probe.py", r'''import sys

BANNER = "Python " + sys.version.split()[0]
"""The banner the tool prints."""
'''))
example(accepts = "python_version_probe", path = "python/probe.py", text = source_file("python/probe.py", r'''import sys

MODERN = sys.version_info >= (3, 10)
"""Whether the interpreter is recent."""
'''))

check("python_array_annotations", paths = ["*.py", "*.pyi"], view = "raw", unless = ["comment"],
      patterns = {"array": r"(->|:)[^=#]*\b(np|numpy)\.ndarray\b", "comment": r"^\s*#"},
      message = "{path} annotates a bare np.ndarray - name the dtype, as npt.NDArray[np.float32], or take\n" +
                "            npt.ArrayLike for inputs:")
example(rejects = "python_array_annotations", path = "python/probe.py", text = source_file("python/probe.py", r"""import numpy as np


def probe(values: np.ndarray) -> int:
    return len(values)
"""))
example(accepts = "python_array_annotations", path = "python/probe.py", text = source_file("python/probe.py", r"""import numpy.typing as npt


def probe(values: npt.ArrayLike) -> int:
    return len(values)
"""))

check("translation_units_open_no_namespace", paths = within(PROJECT_TREES, [".cu", ".cpp"]), view = "raw",
      patterns = {"block": r"namespace\s+[A-Za-z_][A-Za-z0-9_:]*\s*\{|namespace\s*\{"},
      message = "{path} opens a namespace block; a .cu or .cpp reaches its namespace with\n" +
                "            `using namespace ...;` or a `namespace alias = ...;`, never `namespace X { }`:")
example(rejects = "translation_units_open_no_namespace", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""namespace unum::uform {
status_t probe() noexcept { return status_t::success_k; }
} // namespace unum::uform
"""))
example(accepts = "translation_units_open_no_namespace", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""namespace uf = unum::uform;
uf::status_t probe() noexcept { return uf::status_t::success_k; }
"""))

PROJECT_TREE_PATHS = [directory + "/*" for directory in PROJECT_TREES]

check("chevron_launches", paths = PROJECT_TREE_PATHS, view = "raw", patterns = {"launch": "<<<.*>>>"},
      message = "{path} launches a kernel with <<<>>>; use launch_kernel or cuLaunchKernel:")
example(rejects = "chevron_launches", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""inline void probe() { probe_kernel<<<1, 32>>>(); }
"""))
example(accepts = "chevron_launches", path = "tools/probe.cuh", text = source_file("tools/probe.cuh", r"""inline status_t probe() { return cuda_launch(probe_kernel, 1, 32); }
"""))

check("cuda_runtime_includes", paths = PROJECT_TREE_PATHS, view = "raw", patterns = {"include": r"#include\s*<cuda_runtime(_api)?\.h>"},
      message = "{path} includes the CUDA Runtime API; the CUDA sources are Driver-API only:")
example(rejects = "cuda_runtime_includes", path = "src/probe.cu", text = source_file("src/probe.cu", r"""#include <cuda_runtime.h>
"""))
example(accepts = "cuda_runtime_includes", path = "src/probe.cu", text = source_file("src/probe.cu", r"""#include <cuda.h>
"""))

check("banned_vocabulary", paths = PROJECT_TREE_PATHS, view = "raw", patterns = {"word": "(?i)carve|slab|seam|slot"},
      message = "{path} adds carve, slab, seam or slot; write allocate, reserve, buffer, chunk, plane or boundary:")
example(rejects = "banned_vocabulary", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(arena_t &arena) noexcept { return arena.carve(64); }
"""))
example(accepts = "banned_vocabulary", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(arena_t &arena) noexcept { return arena.allocate(64); }
"""))

check("predecessor_unnamed", paths = PROJECT_TREE_PATHS, view = "raw", patterns = {"name": "(?i)UFormTrain"},
      message = "{path} names UFormTrain; the predecessor stack is not named anywhere in this repository:")
example(rejects = "predecessor_unnamed", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""/** Mirrors UFormTrain's scheduler. */
status_t probe() noexcept;
"""))
example(accepts = "predecessor_unnamed", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""/** Schedules one batch per device. */
status_t probe() noexcept;
"""))

check("fprintf_absent", paths = within(PROJECT_TREES, [".c", ".h"]), view = "raw", patterns = {"call": "(?i)fprintf"},
      message = "{path} adds fprintf; host diagnostics are format_into and ::write(STDERR_FILENO, ...):")
example(rejects = "fprintf_absent", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) { fprintf(stderr, "probe"); }
"""))
example(accepts = "fprintf_absent", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) { write(2, "probe", 5); }
"""))

def _stl_smells(c):
    path = c.path()
    keys = ["smell", "mutex"] if path.startswith("test/") or path.startswith("tools/") or path.startswith("bench/") else ["smell"]
    smells = [hit for hit in c.hits(keys) if not c.has("boundary", hit.line)]
    if not smells:
        return []
    return [c.deny(smells, "%s uses std::ranges, std::async, std::mutex, coroutines, std::function, std::shared_ptr\n" % c.path() +
                           "            or std::optional; mark a genuine vendor boundary explicitly:")]

check("stl_smells", _stl_smells, paths = PROJECT_TREE_PATHS, view = "raw", unless = ["boundary"], patterns = {
    "smell": r"std::ranges|std::async|std::function|std::shared_ptr|std::optional|#include <coroutine>|\bco_(await|yield|return)\b",
    "mutex": "std::mutex",
    "boundary": "vendor-boundary",
})
example(rejects = "stl_smells", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(std::function<void()> callback) noexcept;
"""))
example(accepts = "stl_smells", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(std::function<void()> callback) noexcept; // vendor-boundary
"""))

check("multi_index_subscripts", paths = PROJECT_TREE_PATHS, view = "raw", unless = ["note", "defaulted"], patterns = {
    "write": r"[A-Za-z_][A-Za-z0-9_]*\([^()]*,[^()]*\)\s*=[^=]",
    "note": r"^\s*(\*|//)",
    "defaulted": "= *(default|delete)",
}, message = "{path} writes a tensor through the `(row, column)` call form; index it as `tensor[row, column]`:")
example(rejects = "multi_index_subscripts", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe(matrix_t &matrix) noexcept { matrix(1, 2) = 3; }
"""))
example(accepts = "multi_index_subscripts", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""void probe(matrix_t &matrix) noexcept { matrix[1, 2] = 3; }
"""))

check("string_view_parameters", paths = within(["include", "src"], [".cuh", ".hpp"]), view = "raw", unless = ["kept"],
      patterns = {"parameter": r"[(,] *char const *\*", "kept": r"vendor-boundary|char const *\* *(note|detail)\b"},
      message = "{path} adds a `char const *` parameter; API boundaries take sz::string_view_t:")
example(rejects = "string_view_parameters", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""status_t probe(char const *name) noexcept;
"""))
example(accepts = "string_view_parameters", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""status_t probe(sz::string_view_t name) noexcept;
"""))

check("capability_masks_in_engines", paths = ENGINE_HEADERS, view = "code", unless = ["kit"], patterns = {
    "mask": r"^\s*((static|inline|constexpr)\s+)*nk_capability_t(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(;|=|\{)|[(,]\s*nk_capability_t(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*([,)=]|$)",
    "kit": r"\scapability_k\s*=",
}, message = "{path} holds or takes a NumKong capability mask under include/; take the kits src/ picks under it:")
example(rejects = "capability_masks_in_engines", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(nk_capability_t mask) noexcept {}
"""))
example(accepts = "capability_masks_in_engines", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""struct probe_kit_t {
    static constexpr nk_capability_t capability_k = nk_cap_serial_k;
};
"""))

def _classes_out_of_engines(c):
    named = c.hits("class", scope = "file") if c.added() else []
    if not named:
        return []
    return [c.deny(named, "%s names a CPU or GPU class under include/; an engine takes the kits src/ picks per class:" % c.path())]

check("classes_out_of_engines", _classes_out_of_engines, paths = ["include/*.h", "include/*.hpp", "include/*.cuh", "include/*.hip", "include/*.metal"],
      view = "code", when = "always", patterns = {"class": "(^|[^A-Za-z0-9_])(cpu|gpu)_class_t|_variants_"})
example(rejects = "classes_out_of_engines", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe(cpu_class_t kind) noexcept {}
"""))
example(accepts = "classes_out_of_engines", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""template <typename kit_>
inline void probe(kit_ kit) noexcept {}
"""))

def _warps_carry_no_generation(c):
    if not c.added():
        return []
    stepped = []
    in_warp = False
    for number in c.hit_lines(["warp", "step", "close"]):
        if c.has("warp", number):
            in_warp = True
        if in_warp and c.has("step", number):
            stepped.append(number)
        if c.has("close", number):
            in_warp = False
    if not stepped:
        return []
    return [c.deny(stepped, "%s calls a GPU generation's StringZilla step inside a warp type; a warp carries vendor and\n" % c.path() +
                            "            width only, and the generation's scan kit beside it calls the step:")]

check("warps_carry_no_generation", _warps_carry_no_generation, paths = ["*/vram_*_device.cuh", "*/vram_*_device.hip"], view = "code",
      when = "always", patterns = {
          "warp": r"struct [a-z_]*warp[a-z_]* \{|struct hip_warp",
          "step": r"sz_[a-z0-9_]+_(ampere|hopper|blackwell[a-z]*|cdna[0-9])_\(",
          "close": r"^\};",
      })
example(rejects = "warps_carry_no_generation", path = "include/@project_include_prefix@/vram_probe_device.cuh", text = source_file("include/@project_include_prefix@/vram_probe_device.cuh", r"""struct probe_warp_t {
    static __device__ unsigned sum(unsigned value) noexcept { return sz_u32_lanes_sum_ampere_(value); }
};
"""))
example(accepts = "warps_carry_no_generation", path = "include/@project_include_prefix@/vram_probe_device.cuh", text = source_file("include/@project_include_prefix@/vram_probe_device.cuh", r"""struct probe_warp_t {
    static __device__ unsigned shuffle(unsigned value, unsigned lane) noexcept { return __shfl_sync(~0u, value, lane); }
};
struct ampere_probe_scan_t {
    static __device__ unsigned warp_sum(unsigned value) noexcept { return sz_u32_lanes_sum_ampere_(value); }
};
"""))

NEW_LOCKS = (r"\bstd::(recursive_|timed_|recursive_timed_|shared_|shared_timed_)?mutex\b|#\s*include\s*<shared_mutex>|\bfu::spin_mutex_t\b|" +
             r"\bspin_shared_mutex|\bos_unfair_lock|\bpthread_mutex|\bPyMutex")

def _new_mutexes(c):
    path = c.path()
    # Outside tests, a binding source is the binding lock check's to judge.
    if not "test" in path and not "Test" in path and (path.startswith("python/") or path.startswith("cpp/")):
        return []
    keys = ["lock"]
    if c.hits("include") and not any([re.search(r"\bfair_mutex(_t\b|<)", line) for line in c.lines()]):
        keys = ["lock", "include"]
    hits = [hit for hit in c.hits(keys) if _speaks_c_comments(path) or not c.has("note", hit.line)]
    if not hits:
        return []
    return [c.deny(hits, "%s adds a lock other than fu::fair_mutex_t from <forkunion/locks.hpp>; ask first, or protect\n" % c.path() +
                         "            the state by ownership, an atomic protocol or fu::fair_mutex_t:")]

check("new_mutexes", _new_mutexes, view = "code", unless = ["note"],
      paths = within(["include", "src", "cpp", "c", "python"], [".h", ".hpp", ".c", ".cpp", ".cc", ".cxx", ".cu", ".cuh", ".hip", ".m", ".mm"]),
      patterns = {"lock": NEW_LOCKS, "include": r"#\s*include\s*<mutex>", "note": r"^\s*(\*|/\*|//)"})
example(rejects = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline void probe() noexcept {
    std::mutex guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.hpp", text = source_file("src/probe.hpp", r"""inline void probe() noexcept {
    fu::spin_mutex_t guard;
}
"""))
example(rejects = "new_mutexes", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) {
    os_unfair_lock guard = OS_UNFAIR_LOCK_INIT;
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#include <mutex>

inline void probe(fu::fair_mutex_t &guard, fu::fair_mutex<fu::standard_yield_t> &other) noexcept {
    guard.unlock();
    other.unlock();
}
"""))
example(accepts = "new_mutexes", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int probe(int &count) noexcept {
    // One owner, not a std::mutex, keeps this count consistent.
    return ++count;
}
"""))

LAYOUT_PROBES = r"size_of::<|offset_of!|@sizeOf|@offsetOf|MemoryLayout<|Marshal\.(SizeOf|OffsetOf)|unsafe\.(Sizeof|Offsetof)"

check("layout_asserts_absent", view = "prose",
      paths = ["python/*", "javascript/*", "rust/*", "golang/*", "csharp/*", "java/*", "swift/*", "zig/*", "mojo/*", "wolfram/*", "cpp/*"],
      patterns = {"assert": "(assert|==).*(" + LAYOUT_PROBES + ")|(" + LAYOUT_PROBES + ").*(assert|==)"},
      message = "{path} asserts a struct's layout; tests never restate what the compiler already pins,\n" +
                "            and mirrors are checked field by field in review:")
example(rejects = "layout_asserts_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""#[test]
fn probe_layout() {
    assert_eq!(core::mem::offset_of!(uform_probe_t, results), 0);
}
"""))
example(accepts = "layout_asserts_absent", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""pub fn probe_stride(columns: usize) -> usize { columns * core::mem::size_of::<f32>() }
"""))

def _warn_comment_only_diffs(c):
    comment = r"^[+-]\s*(\*|/\*|//|$)"
    if any([c.path().endswith(extension) for extension in [".py", ".pyi", ".mojo", ".sh"]]):
        comment = r"^[+-]\s*(#|$)"
    if not [line for line in c.diff() if re.match("[+-]", line) and not re.match(comment, line)]:
        print("pre-commit: warning: %s changes only whitespace and comments; a wave never re-wraps or rewords\n" % c.path() +
              "pre-commit:             comments it does not otherwise touch")
    return []

check("warn_comment_only_diffs", _warn_comment_only_diffs, view = "raw",
      paths = ["*.c", "*.h", "*.hpp", "*.cpp", "*.cc", "*.cu", "*.cuh", "*.hip", "*.metal", "*.rs", "*.go", "*.swift", "*.zig", "*.ts", "*.mts",
               "*.js", "*.py", "*.pyi", "*.mojo"])
example(warns = "warn_comment_only_diffs", path = "c/@project_include_prefix@/probe.h", head = source_file("c/@project_include_prefix@/probe.h", "int settled(void);\n"),
        text = source_file("c/@project_include_prefix@/probe.h", "int settled(void);\n").replace("for one rule.", "for one rule, edited."))
example(accepts = "warn_comment_only_diffs", path = "c/@project_include_prefix@/probe.h", head = source_file("c/@project_include_prefix@/probe.h", "int settled(void);\n"),
        text = source_file("c/@project_include_prefix@/probe.h", "int settled(int count);\n").replace("for one rule.", "for one rule, edited."))

MIRROR_GLOBS = ["rust/*.rs", "mojo/*.mojo", "swift/*.swift", "zig/*.zig", "csharp/*.cs", "java/*.java", "golang/*.go", "python/*.py", "javascript/*.ts"]

def _struct_fields(text):
    """Each `typedef struct` of a C header by name, with its lines past comments and blank lines."""
    fields = {}
    name = ""
    for line in (text or "").split("\n"):
        if re.match(r"typedef struct [A-Za-z_][A-Za-z0-9_]* \{", line):
            name = line.split()[2]
            fields[name] = []
        if name != "" and not re.match(r"\s*($|//|/\*|\*)", line):
            fields[name].append(line)
        if name != "" and line.startswith("}"):
            name = ""
    return fields

def _struct_mirrors_staged(c):
    verdicts = []
    staged = c.changed()
    for header in c.changed(["c/%s/*.h" % c.setting("project_include_prefix")]):
        before = c.read("head", header)
        if before == None:
            continue
        previous = _struct_fields(before)
        current = _struct_fields(c.read("proposed", header))
        for name in sorted(current.keys()):
            if current[name] == previous.get(name):
                continue
            mirrors = []
            for found in c.grep("proposed", r"(struct|class)\s+" + name + r"([^A-Za-z0-9_]|$)|" + name + r"\s*=\s*extern\s+struct", MIRROR_GLOBS):
                if not found[0] in mirrors and not found[0] in staged:
                    mirrors.append(found[0])
            if mirrors:
                verdicts.append(c.deny(["    " + mirror for mirror in mirrors], "%s changes struct %s without the bindings that lay it out by hand;\n" % (header, name) +
                                                                            "            stage each of them with it, checked field by field:"))
    return verdicts

check("struct_mirrors_staged", _struct_mirrors_staged, trigger = "tree")
example(rejects = "struct_mirrors_staged", path = "c/@project_include_prefix@/probe.h",
        head = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h",
                                                                   "typedef struct uform_probe_t {\n    uform_f32_view_t *results;\n} uform_probe_t;\n"),
                "rust/probe.rs": "pub struct uform_probe_t {\n    pub results: *mut f32,\n}\n"},
        text = source_file("c/@project_include_prefix@/probe.h", "typedef struct uform_probe_t {\n    uform_f32_view_t *results;\n    uform_arena_t arena;\n} uform_probe_t;\n"),
        files = {"rust/probe.rs": "pub struct uform_probe_t {\n    pub results: *mut f32,\n}\n"})
example(accepts = "struct_mirrors_staged", path = "c/@project_include_prefix@/probe.h",
        head = {"c/@project_include_prefix@/probe.h": source_file("c/@project_include_prefix@/probe.h",
                                                                   "typedef struct uform_probe_t {\n    uform_f32_view_t *results;\n} uform_probe_t;\n"),
                "rust/probe.rs": "pub struct uform_probe_t {\n    pub results: *mut f32,\n}\n"},
        text = source_file("c/@project_include_prefix@/probe.h", "typedef struct uform_probe_t {\n    uform_f32_view_t *results;\n    uform_arena_t arena;\n} uform_probe_t;\n"),
        files = {"rust/probe.rs": source_file("rust/probe.rs", "pub struct uform_probe_t {\n    pub results: *mut f32,\n    pub arena: *mut u8,\n}\n")})

# The shared checks judged under this project's settings and paths.

example(rejects = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = """@project_include_prefix@_sibling(
    forkunion FETCHCONTENT_SOURCE_DIR_FORKUNION https://github.com/ashvardanian/ForkUnion
    1111111111111111111111111111111111111111
)
""", files = {"forkunion": gitlink("2222222222222222222222222222222222222222")})
example(accepts = "sibling_pins_agree", path = "cmake/@project_include_prefix@_siblings.cmake", text = """@project_include_prefix@_sibling(
    forkunion FETCHCONTENT_SOURCE_DIR_FORKUNION https://github.com/ashvardanian/ForkUnion
    1111111111111111111111111111111111111111
)
""", files = {"forkunion": gitlink("1111111111111111111111111111111111111111")})

example(rejects = "harness_library_qualified", path = "test/encoder/probe.hpp", text = source_file("test/encoder/probe.hpp", r"""namespace unum::uform::test::encoder {
uf::encoder::tower_t tower;
} // namespace unum::uform::test::encoder
"""))
example(accepts = "harness_library_qualified", path = "test/encoder/probe.hpp", text = source_file("test/encoder/probe.hpp", r"""namespace unum::uform::test::encoder {
tower_t tower;
} // namespace unum::uform::test::encoder
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void test_probe() { fmt::println("probe passed"); }
"""))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void test_probe() { fmt::println(stderr, "probe failed"); }
"""))
example(rejects = "std_collections_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(std::string name) noexcept;
"""))
example(accepts = "std_collections_absent", path = "src/probe.cpp", text = source_file("src/probe.cpp", r"""status_t probe(sz::string_view_t name) noexcept;
"""))
example(accepts = "banners", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""#pragma region Probes

/** Maps a key → its entry. */
inline int probe(int key) noexcept { return key; }

/** Maps a key → its second entry. */
inline int second(int key) noexcept { return key; }

/** Maps a key → its third entry. */
inline int third(int key) noexcept { return key; }

/** Maps a key → its fourth entry. */
inline int fourth(int key) noexcept { return key; }

/** Maps a key → its fifth entry. */
inline int fifth(int key) noexcept { return key; }

/** Maps a key → its sixth entry. */
inline int sixth(int key) noexcept { return key; }

/** Maps a key → its seventh entry. */
inline int seventh(int key) noexcept { return key; }

/** Maps a key → its eighth entry. */
inline int eighth(int key) noexcept { return key; }

/** Maps a key → its ninth entry. */
inline int ninth(int key) noexcept { return key; }

/** Maps a key → its tenth entry. */
inline int tenth(int key) noexcept { return key; }

/** Maps a key → its last entry. */
inline int last(int key) noexcept { return key; }

#pragma endregion Probes
"""))
example(accepts = "abbreviations_spelled_out", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""#include <asm/hwprobe.h>
inline bool zabha(unsigned long extensions) { return extensions & RISCV_HWPROBE_EXT_ZABHA; }
"""))
example(accepts = "abbreviations_spelled_out", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline std::filesystem::path probe() { return std::filesystem::temp_directory_path(); }
"""))
example(accepts = "qualified_names_marked", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""struct probe_t {

    /** Grows the storage, keeping the identifier space from @c id_space in step. */
    void resize(int count) { id_space(count); }

    /** The identifier space. */
    int id_space(int count);
};

/** Types whose alignment fits @c max_align_t. */
template <typename type_>
concept an_aligned_type = requires(type_ value) { alignof(type_) <= alignof(max_align_t); };
"""))
example(rejects = "memcpy_qualified", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void probe(char *to, char const *from) { memcpy(to, from, 8); }
"""))
example(rejects = "memcpy_qualified", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""inline void *probe(char *to, char const *from) { return memcpy(to, from, 8); }
"""))
example(accepts = "thread_local", path = "tools/probe.hpp", text = source_file("tools/probe.hpp", r"""/** Keeps no thread_local counter; the executor owns per-thread state. */
inline int probe() { return 0; }
"""))
example(rejects = "library_arch_flags_unnamed", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline static constexpr bool compiled_k = NUMKONG_ARCH_CUDA_AMPERE_;
"""))
example(accepts = "library_arch_flags_unnamed", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""#if NUMKONG_TARGET_HASWELL
inline static constexpr bool compiled_k = true;
#endif
"""))
example(rejects = "library_gpu_targets_unset", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""target_compile_definitions(probe PRIVATE NUMKONG_TARGET_CDNA3=1)
"""))
example(accepts = "library_gpu_targets_unset", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""target_compile_definitions(probe PRIVATE NUMKONG_TARGET_ROCM=0 STRINGZILLA_TARGET_ROCM=0)
"""))
example(rejects = "cmake_string_surgery", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""string(REPLACE "a" "b" probe_name_ "${probe_source_}")
"""))
example(accepts = "cmake_string_surgery", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""uform_find_library(UFORM_PROBE_LIBRARY probe)
"""))
example(rejects = "identifier_words", path = "include/@project_include_prefix@/probe.hpp", text = source_file("include/@project_include_prefix@/probe.hpp", r"""inline int lend_log(int sink) noexcept { return sink; }
"""))
example(rejects = "identifier_words", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""fn borrowed_descriptor(descriptor: i32) -> i32 { descriptor }
"""))
example(accepts = "identifier_words", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""use std::borrow::Cow;

// The borrow checker orders setup before serving.
fn probe(bytes: &[u8]) -> Cow<'_, [u8]> { Cow::Borrowed(bytes) }
"""))
example(rejects = "identifier_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""let lentStreams: [Int] = []
"""))
example(rejects = "identifier_words", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package probe

func probe(lent *int) int { return *lent }
"""))
example(rejects = "identifier_words", path = "python/probe.py", text = source_file("python/probe.py", r'''"""Reads the tape."""


def tape_lend(tape):
    return tape
'''))
example(accepts = "identifier_words", path = "python/probe.py", text = source_file("python/probe.py", r'''"""Reads the header, which no call may borrow."""

KEYS = ("lend",)  # never lent
'''))
example(rejects = "binding_reference_counts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""typedef struct probe_executor_t {
    probe_handle_t handle;
    atomic_size_t arenas;
} probe_executor_t;
"""))

def _release_files(version, stale = {}):
    """Every version site a release stamps, at one version, with the `stale` contents put over theirs."""
    major, minor, patch = version.split("-")[0].split(".")
    files = {
        "VERSION": version + "\n",
        "package.json": "{\n  \"name\": \"@unum-cloud/uform\",\n  \"version\": \"%s\",\n}\n" % version,
        "Cargo.toml": "[package]\nname = \"uform\"\nversion = \"%s\"\n" % version,
        "Package.swift": "let release = \"https://github.com/unum-cloud/UForm/releases/download/v%s\"\n" % version,
        "pixi.toml": "[workspace]\nversion = \"%s\"\n\n[package]\nversion = \"%s\"\n" % (version, version),
        "mojo/pixi.toml": "[package]\nversion = \"%s\"\n" % version,
        "c/uform/types.h": "#define UFORM_VERSION_MAJOR %s\n#define UFORM_VERSION_MINOR %s\n#define UFORM_VERSION_PATCH %s\n" % (major, minor, patch),
    }
    files.update(stale)
    return files

example(accepts = "message_release", message = "Release: v4.1.0-rc.2\n", files = _release_files("4.1.0-rc.2"))
example(rejects = "message_release", message = "Release: v4.1.0-rc.2\n",
        files = _release_files("4.1.0-rc.2", {"Cargo.toml": "[package]\nname = \"uform\"\nversion = \"4.1.0-rc.1\"\n"}))
example(rejects = "message_release", message = "Release: v4.1.0-rc.2\n",
        files = _release_files("4.1.0-rc.2", {"pixi.toml": "[workspace]\nversion = \"4.1.0-rc.2\"\n\n[package]\nversion = \"4.1.0-rc.1\"\n"}))
example(rejects = "message_release", message = "Release: v4.1.0\n",
        files = _release_files("4.1.0", {"c/uform/types.h": "#define UFORM_VERSION_MAJOR 4\n#define UFORM_VERSION_MINOR 0\n#define UFORM_VERSION_PATCH 0\n"}))
example(rejects = "message_subject", message = "Make: Bump the version\n", files = _release_files("4.1.0"))

# endregion UForm Rules
