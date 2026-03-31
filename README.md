# NEAT Cat 100m Track Simulation

This project is the public, source-first, fresh-start version of a C++ locomotion sandbox focused on training cat-like creatures to run a 100-meter straight track using NEAT-style evolution.

If someone clones this repository, the goal is for them to receive the codebase, the app entry points, the launcher, and the instructions needed to start their own experiments from scratch.

This README is intentionally detailed. It is written for three kinds of people:

- someone who only wants to double-click a launcher and see the sim open
- someone who wants to build the project themselves from source
- someone who wants to understand what the project is doing under the hood before they trust it

## What This Repo Is

This repo is a C++ simulation and experiment framework for evolving locomotion behavior in a procedural race environment.

The public version is meant to be a clean starter:

- source code is included
- launch instructions are included
- build instructions are included
- generated local build folders are not tracked
- your personal saved training checkpoints are not tracked
- your obvious back-and-forth conversation logs are not tracked

That means a fresh clone should behave like a clean lab notebook, not like a copy of your in-progress machine state.

## What This Repo Is Not

This repository is not a prepackaged commercial installer.

Cloning it does **not** mean:

- the final app is already installed
- every dependency is already on the machine
- your previous training history will appear automatically
- the user will instantly inherit your saved best performers

Instead, cloning it gives someone:

- the simulation source
- the training and replay app entry points
- the race executable target
- the launcher batch file
- the documentation to build and run it

## High-Level Idea

At a high level, the project trains virtual cats to move down a 100-meter lane.

The system combines:

- a creature body model
- a simple deterministic physics layer
- a neural controller representation
- evolutionary selection and mutation
- experiment storage and replay tools
- optional viewer / dashboard tools

The race mode is the most immediately interesting part for normal use. It runs many cats in parallel, scores them by locomotion performance, and keeps producing improved behavior over time.

## Folder Layout

At the top level of this project folder:

- `evolutionary-locomotion-lab/`
  The actual C++ project.
- `Launch NEAT Cat 100m track Simulation.bat`
  Double-click launcher for Windows.
- `README.md`
  This document.
- `.gitignore`
  Public-repo guardrails so local logs, screenshots, conversations, builds, and saved checkpoints do not get committed.

Inside `evolutionary-locomotion-lab/`:

- `apps/`
  Executable entry points such as trainer, replay, dashboard, viewer, and race.
- `include/`
  Public headers.
- `src/`
  Core implementation.
- `scripts/`
  Support scripts if present.
- `experiments/`
  Generated run/checkpoint output created locally when the sim is used.
- `build-win/`, `build-vs/`, `build/`
  Local build output directories. These are intentionally not tracked in the public repo.

## Main Executables

The CMake project defines several tools:

- `ellab_train`
  General training executable.
- `ellab_replay`
  Replay a saved run/checkpoint set.
- `ellab_compare`
  Compare runs.
- `ellab_dashboard`
  Interactive dashboard launcher.
- `ellab_viewer`
  Graphical viewer when GLFW/OpenGL support is available.
- `ellab_race`
  The 100-meter race simulation entry point.

For most people using this repo for the first time, `ellab_race` is the main thing they care about.

## Easiest Way To Run On Windows

If you are on Windows and this project already has a valid local build, the simplest path is:

1. Open the project folder.
2. Double-click:
   `Launch NEAT Cat 100m track Simulation.bat`

What the launcher does:

- looks for the Windows race executable
- if it exists, it launches it
- if it does not exist, it attempts to build the project with CMake
- if the build fails, it prints a message explaining that C++ build tools are missing

The launcher currently starts race mode with:

```bat
ellab_race.exe --population 1000
```

That means it boots the 100-meter race with a population size of 1000 agents/workers for the run logic already implemented in this project.

## Manual Build On Windows

If you prefer to build manually:

1. Install CMake.
2. Install Visual Studio with C++ desktop build tools.
3. Open PowerShell in `evolutionary-locomotion-lab`.
4. Run:

```powershell
cmake -S . -B build-win -DCMAKE_BUILD_TYPE=Release -DELLAB_FETCH_GLFW=ON
cmake --build build-win --config Release -j
```

After that, the race executable should be available at:

```text
evolutionary-locomotion-lab\build-win\Release\ellab_race.exe
```

Then you can run it directly:

```powershell
.\build-win\Release\ellab_race.exe --population 1000
```

## Manual Build Notes

`ELLAB_FETCH_GLFW=ON` tells CMake to fetch GLFW if it is not already installed. That helps the graphical pieces build more reliably on fresh systems.

If OpenGL / GLFW support is unavailable, some viewer features may degrade to stub behavior, but the core project structure remains understandable and buildable.

## Fresh Start Behavior

This public repo is intentionally configured so that personal training progress is not committed.

That means:

- your local `experiments/` folder can continue to exist on your machine
- your checkpoints can continue to exist on your machine
- your summaries can continue to exist on your machine
- but those generated artifacts are ignored by git in this public-facing repo

This is the correct behavior for a public starter because it keeps the repository:

- cleaner
- smaller
- easier to understand
- less personal
- less confusing to newcomers

When somebody new clones the repo, they should create their own experiment history.

## How New Training Data Gets Created

When the race sim runs, it creates experiment output under:

```text
evolutionary-locomotion-lab\experiments\
```

Typical generated files can include things like:

- `checkpoint.txt`
- `allcheckpoints.txt`
- `SIM_SUMMARY.txt`

Those are runtime outputs, not source code. They are useful locally, but they are not part of the clean public starter state.

## What Someone Should Expect After Cloning

A new user cloning the repository should expect this flow:

1. Clone repo.
2. Install CMake and C++ build tools if needed.
3. Build the project.
4. Launch race mode.
5. Let the sim create new local experiment data.

They should **not** expect:

- your existing best cat
- your previous run history
- your local screenshots
- your terminal conversation logs
- your saved struggle notes

## Public Repo Hygiene

This project intentionally excludes:

- local build directories
- local experiments/checkpoints
- obvious conversation logs
- obvious screenshot/debug capture files
- local note dumps tied to your personal workflow

This is important because public repositories should present the reusable project, not every artifact that happened to exist on one person’s machine.

## Running Race Mode

The race mode is the easiest thing to demo because it directly reflects the “100m track simulation” idea in the project title.

Typical command:

```powershell
.\build-win\Release\ellab_race.exe --population 1000
```

You can lower the population if you want a lighter test:

```powershell
.\build-win\Release\ellab_race.exe --population 100
```

Or something very small for quick sanity checks:

```powershell
.\build-win\Release\ellab_race.exe --population 10
```

Smaller values are good when you want to verify that the executable launches without committing to a long run.

## Other Useful Tools

The project contains more than just the race binary.

Examples:

### Train

```powershell
.\build-win\Release\ellab_train.exe --population 1000 --generations 250 --worlds 14 --eval-seconds 12 --terrain flat --run-name cat_locomotion_cpp
```

### Replay

```powershell
.\build-win\Release\ellab_replay.exe experiments\some_run_name
```

### Dashboard

```powershell
.\build-win\Release\ellab_dashboard.exe
```

### Viewer

```powershell
.\build-win\Release\ellab_viewer.exe experiments\some_run_name
```

## Controls Mentioned By The Underlying Project

The project’s own documentation describes viewer controls like:

- `P` pause/resume
- `Q` creative cam toggle
- `W/A/S/D` movement
- mouse look
- `Space` up
- `Ctrl` down
- `Shift` speed boost
- `Esc` exit

Those controls matter primarily for viewer / visual replay workflows.

## If The Launcher Fails

If double-clicking the launcher does not work, the most common reasons are:

- CMake is not installed
- Visual Studio C++ build tools are not installed
- Windows blocks execution in that environment
- the project needs to be rebuilt after toolchain changes

In that case:

1. Open PowerShell in the project folder.
2. Change into `evolutionary-locomotion-lab`.
3. Run the manual build commands from this README.
4. Launch `ellab_race.exe` manually once the build finishes.

## Why The Public Repo Is Kept Fresh

A public repository should usually answer:

- what is the project?
- how do I build it?
- how do I run it?
- where does my own data go?

It should not force newcomers to decode:

- someone else’s old experiments
- someone else’s crash screenshots
- someone else’s chat transcripts with AI tools
- someone else’s half-finished local struggle notes

That is why this public version is designed as a clean entry point while still letting you keep your real local project history on your own machine.

## Suggested First-Time Demo Flow

If someone is opening this repo for the first time, the easiest path is:

1. Read this README.
2. Double-click the launcher.
3. If needed, install build tools and rebuild.
4. Start with a smaller population like `10` or `100` for a quick sanity check.
5. Move to `1000` when they want the full intended race simulation behavior.

## Summary

This repository is best thought of as:

- a public source distribution
- a fresh simulation starter
- a buildable Windows C++ project
- a 100-meter NEAT-style cat race sandbox

It is **not** meant to be a snapshot of your personal saved training machine state.

That separation is intentional, and it is what makes the public version actually useful to other people.
