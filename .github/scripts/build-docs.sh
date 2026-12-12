#!/usr/bin/env bash
# Writes the symbol bundle unum.cloud renders: each binding's own tool output, or its sources where no tool emits one.
#
#     .github/scripts/build-docs.sh        # → build/uform_docs_<version>.tar.gz
set -euo pipefail
version=$(cat VERSION)
name=uform_docs_$version out=build/uform_docs_$version
rm -rf "$out" && mkdir -p "$out"/{doxygen,headers,python,rust,swift,javascript,go,mojo} build/docs-scratch/library

rm -rf build/xml && (cd docs && doxygen conf.dox) && cp -r build/xml/. "$out/doxygen"
git ls-files ':(glob)c/uform/*.h' ':(glob)cpp/uform/*.hpp' \
    ':(glob)include/uform/**/*.hpp' ':(glob)include/uform/**/*.cuh' | xargs cp --parents -t "$out/headers"
griffe dump uform --search python --no-inspection --docstyle google --full --output "$out/python/uform.json"
cp python/uform/lib.pyi "$out/python/"
# Stable 1.100 emits rustdoc's JSON only behind `-Z unstable-options`, so this one step bootstraps it.
UFORM_LIBRARY_DIR=$PWD/build/docs-scratch/library RUSTC_BOOTSTRAP=1 \
    cargo rustdoc --lib -- -Z unstable-options --output-format json
cp "${CARGO_TARGET_DIR:-target}/doc/uform.json" "$out/rust/"
# CMake writes this module map only into a Swift artifact; here it points at the checkout's headers instead.
printf 'module UFormC {\n    header "../../c/uform/uform.h"\n    export *\n}\n' > build/docs-scratch/module.modulemap
swiftc -emit-module -emit-module-path build/docs-scratch/UForm.swiftmodule -module-name UForm \
    -package-name UForm -parse-as-library -I build/docs-scratch -I c \
    -emit-symbol-graph -emit-symbol-graph-dir "$out/swift" swift/{Types,Model,Encode,Train}.swift
cp javascript/*.ts "$out/javascript/"
cp golang/*.go go.mod "$out/go/" && rm -f "$out"/go/*_test.go
# `mojo doc` needs only the compiler, not the environment `pixi.toml` builds the library into.
pixi exec -c conda-forge -c https://conda.modular.com/max --spec 'mojo>=1.2.0,<1.3' \
    mojo doc -o "$out/mojo/uform.json" mojo/uform
cp mojo/uform/__init__.mojo "$out/mojo/"
# griffe, rustdoc, Mojo and Doxygen's body locations hold absolute paths, which would leak the build machine's
# directories.
sed -i "s|$PWD/||g; s|$PWD|.|g; s|$HOME|~|g" "$out/python/uform.json" "$out/rust/uform.json" "$out/mojo/uform.json" \
    "$out"/swift/*.json "$out"/doxygen/*.xml
printf '{"project":"uform","version":"%s","commit":"%s"}\n' "$version" "$(git rev-parse HEAD)" > "$out/manifest.json"
tar -czf "build/$name.tar.gz" -C build "$name"
