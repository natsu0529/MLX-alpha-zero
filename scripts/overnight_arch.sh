#!/bin/bash
# Overnight comparison of network sizes at equal time. Run on a quiet machine:
#   tmux new -s arch 'caffeinate -dims scripts/overnight_arch.sh'
# Takes about 4.5 hours. Everything goes to checkpoints/overnight-arch/ (log: run.log).
set -u
cd "$(dirname "$0")/.."
DATA=${DATA:-../mac-alpha-zero/data/chessbench}
OUT=checkpoints/overnight-arch
MINUTES=${MINUTES:-60}
GAMES=${GAMES:-128}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

pretrain() {  # name, extra arguments...
  local name=$1; shift
  ./build/maz pretrain "$DATA/train-policy.npz" "$DATA/train-value.npz" \
    --held-out "$DATA/test-policy.npz" "$DATA/test-value.npz" \
    --checkpoint "$OUT/$name.safetensors" "$@"
}

echo "=== $(date) start; busiest programs:"
ps -Ao %cpu,comm -r | head -6

# 1. Speed of a training step, MLX against MPSGraph gradients (64x6, 600 steps each).
for g in mlx mps16; do
  echo "=== $(date) speed: 600 steps with --gradients $g"
  time pretrain speed-$g --channels 64 --blocks 6 --steps 600 --eval-every-steps 600 --gradients $g
done

# 2. The same training time for each size.
for size in "64 6" "96 10" "128 6"; do
  set -- $size
  echo "=== $(date) pretrain $1x$2 for $MINUTES minutes"
  pretrain $1x$2 --channels $1 --blocks $2 --minutes $MINUTES --eval-every-minutes 10
done

# 3. Strength at about the same search time: one simulation costs about 3.7 ms for 64x6
#    and about 7.3 ms for 96x10 and 128x6 (256 games), so 64x6 gets twice the simulations.
for run in "64x6 64" "64x6 32" "96x10 32" "128x6 32"; do
  set -- $run
  echo "=== $(date) $1 with $2 simulations against Stockfish 1600"
  ./build/maz match chess --checkpoint "$OUT/$1.safetensors" --simulations $2 --levels 1600 --games $GAMES
done
for other in 96x10 128x6; do
  echo "=== $(date) $other with 32 simulations against 64x6 with 64"
  ./build/maz match chess --checkpoint "$OUT/$other.safetensors" --simulations 32 --no-policy \
    --opponent "$OUT/64x6.safetensors" --opponent-simulations 64 --games $GAMES
done

# 4. Self-play speed with each size (3 minutes each, no training).
for size in "64 6" "96 10" "128 6"; do
  set -- $size
  echo "=== $(date) self-play speed with $1x$2"
  ./build/maz train chess --minutes 3 --anchor-fraction 0 --min-buffer 100000000 --eval-every 100000 \
    --channels $1 --blocks $2 --init-weights "$OUT/$1x$2.safetensors" \
    --checkpoint "$OUT/selfplay-$1x$2.safetensors" 2>&1 | grep -E "Self-play|maz train:"
done
echo "=== $(date) done"
