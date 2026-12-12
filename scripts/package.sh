#!/bin/bash
# Packs build/maz with the MLX library it was linked against into
# dist/mlx-alpha-zero-<version>-macos-arm64.tar.gz, so it runs without Python or MLX installed.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(./build/maz --version | cut -d' ' -f2)
mlx_lib=$(grep '^MLX_ROOT:' build/CMakeCache.txt 2>/dev/null | cut -d= -f2 || true)
if [ -z "$mlx_lib" ]; then
  mlx_lib=$(otool -l build/maz | awk '/LC_RPATH/{getline; getline; print $2}' | grep 'mlx/lib$' | head -1)
  mlx_lib=${mlx_lib%/lib}
fi
mlx_lib=$mlx_lib/lib
name=mlx-alpha-zero-$version-macos-arm64
stage=$(mktemp -d)/$name
mkdir -p "$stage/bin" "$stage/lib" dist

cp build/maz "$stage/bin/"
# mlx.metallib holds MLX's GPU kernels; MLX looks for it next to libmlx.dylib.
cp "$mlx_lib/libmlx.dylib" "$mlx_lib/libjaccl.dylib" "$mlx_lib/mlx.metallib" "$stage/lib/"
cp LICENSE THIRD_PARTY.md "$stage/"
cp docs/release-readme.md "$stage/README.md"

for rpath in $(otool -l "$stage/bin/maz" | awk '/LC_RPATH/{getline; getline; print $2}'); do
  install_name_tool -delete_rpath "$rpath" "$stage/bin/maz"
done
install_name_tool -add_rpath @loader_path/../lib "$stage/bin/maz"
codesign --force --sign - "$stage/bin/maz"

test "$("$stage/bin/maz" --version)" = "maz $version"
tar -czf "dist/$name.tar.gz" -C "$(dirname "$stage")" "$name"
(cd dist && shasum -a 256 "$name.tar.gz" | tee "$name.tar.gz.sha256")
