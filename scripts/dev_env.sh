# macOS dev only: xgboost needs an OpenMP runtime (libomp). Without Homebrew we reuse the copy
# bundled inside scikit-learn's wheel. Linux/Docker/CI do not need this. Usage: source scripts/dev_env.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
if [ "$(uname)" = "Darwin" ]; then
  export DYLD_FALLBACK_LIBRARY_PATH="$ROOT/.venv/lib/python3.9/site-packages/sklearn/.dylibs:/usr/local/lib:/usr/lib"
fi
