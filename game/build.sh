#!/usr/bin/env sh

SRC="bitboard_env.c"
OUT="othello.so"

gcc -O3 -Wall -Wextra -fPIC -shared "$SRC" -o "$OUT"
