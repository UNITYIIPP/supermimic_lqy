#!/usr/bin/env bash
# Legacy deployment entry point; install the current checkout, never launch hardware.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/install.sh" "$@"
