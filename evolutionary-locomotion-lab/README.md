# Evolutionary Locomotion Lab (C++)

A full C++ research platform for evolving locomotion behaviors in virtual creatures.

## Architecture

- `core`: runtime configuration and RNG
- `neural`: NEAT-inspired evolving neural topology (`Genome`)
- `physics`: terrain + physics backend (`LiteCreature` currently implemented)
- `simulation`: rollout evaluator and fitness computation
- `evolution`: parallel population trainer
- `experiments`: manifests, metrics, checkpoints, run listing
- `visualization`: replay system (ASCII real-time)
- `ui`: interactive CLI dashboard

## Repository Layout

- `include/ellab/...` headers
- `src/...` implementation
- `apps/train.cpp` trainer executable
- `apps/replay.cpp` replay best/archived individuals
- `apps/viewer.cpp` graphical replay viewer (GLFW/OpenGL)
- `apps/compare.cpp` run comparison utility
- `apps/dashboard.cpp` interactive run launcher
- `experiments/` generated runs

## Core Features Implemented

- Creature model: spine + 4 limbs + 2 joints/limb (configurable)
- Muscle model: force scaling by energy, fatigue, recovery
- Controller: evolving neural network with mutable topology
- Evolution: elite retention, tournament selection, crossover, mutations
- Fitness: distance - energy penalty + stability bonus - fall penalty
- Parallelization: multi-worker evaluation using `std::async`
- Replay: play best agents from checkpoints
- Graphical UI: native windowed creature viewer
- Experiment management: manifests, CSV metrics, checkpoints

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

To auto-download GLFW for the UI viewer if not installed system-wide:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DELLAB_FETCH_GLFW=ON
cmake --build build -j
```

## Run Training

```bash
./build/ellab_train \
  --population 1000 \
  --generations 250 \
  --worlds 14 \
  --eval-seconds 12 \
  --terrain flat \
  --run-name cat_locomotion_cpp
```

## Replay Best Individual

```bash
./build/ellab_replay experiments/cat_locomotion_cpp
```

Optional generation history index:

```bash
./build/ellab_replay experiments/cat_locomotion_cpp --generation-index 60
```

## Graphical Viewer (UI)

```bash
./build/ellab_viewer experiments/cat_locomotion_cpp
```

Controls:
- `P`: pause/resume
- `Q`: toggle 3D Creative Cam
- `W/A/S/D`: move in Creative Cam
- `Mouse`: look around in Creative Cam
- `Space`: move up (Creative Cam)
- `Ctrl`: move down (Creative Cam)
- `Shift`: speed boost (Creative Cam)
- `Esc`: exit

## Compare Runs

```bash
./build/ellab_compare \
  experiments/cat_locomotion_cpp \
  experiments/another_run
```

## Dashboard (Interactive CLI)

```bash
./build/ellab_dashboard
```

## 1000-Cat 3D Race Sim (New)

Starts a 3D 100m straight-line race environment with continuous learning, top-10 leaderboard, fastest-time HUD, and autosave checkpoints every 5 minutes.

Create next sim folder automatically (`sim N+1`):

```bash
./build/ellab_race --population 1000
```

Resume a specific sim folder:

```bash
./build/ellab_race --population 1000 --sim 1
```

All sim data is saved under `experiments/sim N/`:
- `checkpoint.txt` (brains + agent state)
- `SIM_SUMMARY.txt` (fastest time, runtime, generation, population)

## Notes

- The current build is entirely C++ and does not rely on Python.
- The physics backend is the deterministic lite backend now.
- Box2D integration can be added behind the same interfaces in `physics/` without changing the trainer API.
- If GLFW/OpenGL dev packages are unavailable, `ellab_viewer` builds as a stub and prints install guidance.
