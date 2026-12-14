#!/bin/bash
# The overnight run: 8 hours of training on ChessBench and self-play, then matches against
# Stockfish. Run on a quiet machine:
#   tmux new -s night 'caffeinate -dims scripts/overnight.sh'
# About 10 hours with the evaluations. Everything goes to checkpoints/overnight/ (run.log).
# ChessBench is CC BY 4.0: credit it wherever these weights go.
set -u
cd "$(dirname "$0")/.."
DATA=${DATA:-../mac-alpha-zero/data/chessbench}
OUT=${OUT:-checkpoints/overnight}
PRETRAIN_MINUTES=${PRETRAIN_MINUTES:-360}
SELFPLAY_MINUTES=${SELFPLAY_MINUTES:-120}
CHANNELS=${CHANNELS:-64}
BLOCKS=${BLOCKS:-6}
# Simulation counts of the final matches, e.g. "128 64" to also measure a larger network
# at about the search time of 64x6 with 128.
SIMULATIONS=${SIMULATIONS:-128}
GAMES=${GAMES:-128}
# Weights of an earlier night to play the result against, 128 simulations each: the
# measure of which network is stronger. The Stockfish levels mostly reward finishing won games.
BASELINE=${BASELINE:-}
BASELINE_GAMES=${BASELINE_GAMES:-256}
EVAL_EVERY=${EVAL_EVERY:-400}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

echo "=== $(date) start: ${CHANNELS}x$BLOCKS, $PRETRAIN_MINUTES minutes of pretraining, $SELFPLAY_MINUTES of self-play; busiest programs:"
ps -Ao %cpu,comm -r | head -6

echo "=== $(date) pretrain ${CHANNELS}x$BLOCKS on ChessBench"
./build/maz pretrain "$DATA/train-policy.npz" "$DATA/train-value.npz" \
  --held-out "$DATA/test-policy.npz" "$DATA/test-value.npz" \
  --channels "$CHANNELS" --blocks "$BLOCKS" --minutes "$PRETRAIN_MINUTES" --eval-every-minutes 30 \
  --checkpoint "$OUT/pretrained.safetensors" || exit 1

echo "=== $(date) self-play from the pretrained weights, half of each batch from ChessBench"
./build/maz train chess --channels "$CHANNELS" --blocks "$BLOCKS" --minutes "$SELFPLAY_MINUTES" --init-weights "$OUT/pretrained.safetensors" \
  --anchor-data "$DATA/train-policy.npz" "$DATA/train-value.npz" \
  --eval-every "$EVAL_EVERY" --save-eval-weights --checkpoint "$OUT/chess.safetensors" || exit 1

# The earlier 8-hour pretraining in the research repository scored 0.550 against
# Stockfish 1600 with 128 simulations; these are the numbers to compare with it.
for weights in pretrained chess; do
  echo "=== $(date) $weights against Stockfish"
  ./build/maz match chess --checkpoint "$OUT/$weights.safetensors" --simulations $SIMULATIONS \
    --levels 1320 1600 2000 --games "$GAMES" --endings
done
echo "=== $(date) self-play weights against the pretrained weights, 128 simulations each"
./build/maz match chess --checkpoint "$OUT/chess.safetensors" --simulations 128 --no-policy \
  --opponent "$OUT/pretrained.safetensors" --opponent-simulations 128 --games "$GAMES" --endings
if [ -n "$BASELINE" ]; then
  for weights in pretrained chess; do
    echo "=== $(date) $weights against $BASELINE, 128 simulations each"
    ./build/maz match chess --checkpoint "$OUT/$weights.safetensors" --simulations 128 --no-policy \
      --opponent "$BASELINE" --opponent-simulations 128 --games "$BASELINE_GAMES" --endings
  done
fi
echo "=== $(date) done"
