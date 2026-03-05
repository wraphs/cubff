# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**CuBFF** (CUDA-based Brainfuck-like Framework) is a high-performance implementation of a self-modifying "soup" of programs that demonstrates the emergence of self-replicators through simple computational interactions. This is research code from the paper ["Computational Life: How Well-formed, Self-replicating Programs Emerge from Simple Interaction"](https://arxiv.org/abs/2406.19108).

### Key Concepts

**Artificial Life Simulation**: The system maintains a population ("soup") of small programs (64 bytes each) that:
- Interact with each other in pairs
- Undergo random mutations
- Compete for survival
- Spontaneously evolve self-replicating behaviors

**Self-Replication Detection**: Programs are tested for self-replication by running them through 13 iterations with noise, checking if they can consistently reproduce themselves (threshold: 5+ matching bytes across iterations).

**Computational Models**: Multiple "languages" are implemented, including:
- **BFF**: Brainfuck-like with dual read/write heads
- **Forth**: Stack-based with memory operations
- **SUBLEQ**: Single-instruction architecture (subtract and branch)

### Technical Implementation

The codebase uses NVIDIA CUDA for GPU acceleration (with OpenMP CPU fallback), enabling:
- Parallel execution of thousands of programs simultaneously
- High-throughput evolutionary simulations (millions of operations per second)
- Real-time statistical analysis and visualization

## Build System

### Dependencies

**Required Libraries**:
- **Build essentials**: C++17 compiler (g++ or clang++)
- **Brotli**: Compression library for measuring program complexity
- **CUDA Toolkit** (optional): For GPU acceleration
- **OpenMP** (optional): For CPU parallelization fallback
- **pybind11** (optional): For Python bindings

**Installation**:

On Debian/Ubuntu systems:
```bash
sudo apt install build-essential libbrotli-dev
# For CUDA (if available):
# Install NVIDIA CUDA Toolkit from https://developer.nvidia.com/cuda-downloads
# For Python bindings:
sudo apt install python3-pybind11
```

On Arch Linux:
```bash
sudo pacman -S brotli base-devel
# For CUDA: Install cuda from AUR or official repo
# For Python: sudo pacman -S pybind11
```

On macOS:
```bash
brew install brotli
# CUDA not supported on macOS - automatically uses OpenMP
# For Python: brew install pybind11
```

Or use Nix: `nix develop` (all dependencies included)

### Building

Build commands:
- **CUDA-enabled version** (default, requires NVIDIA GPU): `make`
- **CPU-only version** (uses OpenMP for parallelization): `make CUDA=0`
- **With Python bindings**: `make CUDA=0 PYTHON=1`
- **Clean build**: `make clean`

**Platform-Specific Behavior**:
- The Makefile automatically detects macOS and disables CUDA
- On Linux with CUDA Toolkit installed, CUDA builds are default
- CPU builds use OpenMP for multi-core parallelism

**Build Artifacts**:
- `bin/main` - Main executable for running simulations
- `bin/cubff*.so` - Python shared library (if `PYTHON=1`)
- `build/*.o` - Intermediate object files
- `build/*.d` - Dependency tracking files

### Testing

Run tests for a specific language:
```bash
./test.sh <language>
```

The test script:
1. Expects ground truth data in `testdata/<language>.txt`
2. Runs a deterministic simulation (256 epochs, seed 10248)
3. Compares output against ground truth

## Core Architecture

### Language System

The codebase implements multiple "languages" (computational models) for evolving programs. This modular design allows researchers to experiment with different computational substrates for artificial life.

#### Language Architecture

1. **Language definition files** (`*.cu`):
   - Each `.cu` file defines a language variant by including a header and setting preprocessor flags
   - Example: [bff.cu](bff.cu) includes `bff.inc.h` with `#define BFF_HEADS`
   - The actual language implementation lives in `.inc.h` files
   - These files are compiled as CUDA kernels (or C++ with CPU fallback)

2. **Core language headers** (`*.inc.h`):
   - [bff.inc.h](bff.inc.h) - Brainfuck-like language with dual-head pointer model
   - [forth.inc.h](forth.inc.h) - Forth-like stack-based language
   - Each language must implement:
     - `Evaluate()` - Execute program for N steps
     - `PrintProgram()` - Convert bytes to human-readable format
     - `Parse()` - Convert text to program bytes
     - `InitByteColors()` - Define RGB colors for visualization
     - `GetOpKind()` - Classify operation types for analysis

3. **Registration mechanism**:
   - Languages auto-register using the `REGISTER()` macro in [common.h](common.h)
   - At runtime, languages are looked up by name via `GetLanguage()`
   - Enables dynamic language selection via `--lang` CLI flag

#### Available Languages

**BFF Variants** (Brainfuck-like, 7 variants):
- `bff` - Two-headed pointer model with loop constructs
- `bff8` - 8-bit addressing variant
- `bff_noheads` - Single-pointer model (heads start uninitialized)
- `bff_noheads_4bit` - 4-bit instruction encoding
- `bff8_noheads` - 8-bit without heads
- `bff_perm` - Permutation operations variant
- `bff_selfmove` - Self-modifying code variant

**Forth Variants** (Stack-based, 4 variants):
- `forth` - Standard stack machine with memory
- `forthcopy` - Copy-specific operations
- `forthtrivial` - Simplified instruction set
- `forthtrivial_reset` - Trivial with reset capability

**SUBLEQ Variants** (One-instruction architecture, 2 variants):
- `subleq` - Standard subtract-and-branch-if-less-than-or-equal
- `rsubleq4` - Reverse SUBLEQ with 4-byte addressing

See [.github/workflows/pull_request.yml](.github/workflows/pull_request.yml) for the complete tested language list.

#### Language-Specific Details

**BFF Instruction Set**:
```
[ ] - Loop start/end (Brainfuck-style while-nonzero)
+ - - Increment/decrement at head0
. , - Copy: head0→head1 and head1→head0
< > - Move head0 left/right
{ } - Move head1 left/right
```

**Forth Operations**:
```
0x0-0x1 - Read0/Read1 (memory → stack)
0x2-0x3 - Write0/Write1 (stack → memory)
0x4-0x6 - Dup/Drop/Swap (stack manipulation)
0x7     - If0 (conditional execution)
0x8-0xB - Inc/Dec/Add/Sub (arithmetic)
0x40-0x7F - Immediate constants (64 values)
0x80-0xFF - Relative jumps (128 targets)
```

**SUBLEQ Format**:
```
[addr1, addr2, addr3] - Subtract and branch
tape[addr1] -= tape[addr2]
if (result <= 0) jump to addr3
```

### Simulation Architecture

The simulation framework ([common_language.h](common_language.h)) provides a complete evolutionary computation environment.

#### Device Abstraction Layer

Enables seamless switching between CUDA (GPU) and CPU execution:

**Memory Management**:
- `DeviceMemory<T>` template - Abstracts host/device memory transfers
- CUDA mode: Uses `cudaMalloc`, `cudaMemcpy`, `cudaFree` for GPU memory
- CPU mode: Uses standard `malloc`, `memcpy`, `free` with host memory
- Automatic synchronization between host and device

**Kernel Execution**:
- `RUN(grid, block, kernel, ...)` macro - Abstracts parallel execution
- CUDA mode: Launches GPU kernels with `kernel<<<grid, block>>>(args)`
- CPU mode: Uses OpenMP parallel for loops with thread-level parallelism
- Default: 32 threads per block (CUDA warp size)

#### Core Simulation Loop

The `RunSimulation()` function in [common_language.h](common_language.h) implements the main evolutionary algorithm:

**Epoch Structure**:
1. **Initialization** - Create random or zero-initialized program soup
2. **Shuffle** - Randomize program pairing for interactions
3. **Mutation** - Apply random byte changes (probability: ~1/(256×16))
4. **Execution** - Run program pairs for up to 8,192 steps each
5. **Statistics** - Collect entropy, compression, self-replication metrics
6. **Callback** - Invoke user-defined analysis/logging
7. **Checkpointing** - Save simulation state (optional)

**Program Storage**:
- Each program: `kSingleTapeSize = 64` bytes
- Default soup size: 131,072 programs (128K)
- Total memory: ~8MB for default configuration
- Programs interact on shared tape: 2 × 64 = 128 bytes per interaction

**Interaction Patterns**:
- **Random pairs** (default) - Fisher-Yates shuffle each epoch
- **Fixed shuffle** - Deterministic pattern based on epoch number
- **Custom graph** - Load interaction network from file via `--interaction_pattern`
- **Cyclic** - Sequential pairing without permutation

**Persistence Features**:
- `--checkpoint_dir` - Save simulation snapshots with epoch metadata
- `--load` - Resume from previous checkpoint
- `--save_interval` - Frequency of automatic saves
- `--reset_interval` - Periodic reinitialization while preserving history

#### Self-Replication Evaluation

The `CheckSelfRep` kernel rigorously tests for self-replication capability:

**Testing Methodology**:
- **Iterations**: 13 independent test runs per program
- **Noise injection**: Random bytes added to second half of tape
- **Extra generations**: 4 additional execution rounds per iteration
- **Consistency check**: Count matching bytes across all iterations
- **Threshold**: `kSelfrepThreshold = 5` matching bytes required

**Scoring**:
- Programs receive a score (0-64) based on consistency
- Score represents the number of bytes that reliably self-replicate
- Scores stored per program in `SimulationState::replication_per_prog`
- Enable with `--eval_selfrep` flag

**Performance Notes**:
- Self-replication testing is computationally expensive
- Recommended to run periodically, not every epoch
- Use `--callback_interval` to control evaluation frequency

### Main Entry Point

[main.cc](main.cc) provides the command-line interface and orchestration logic:

#### Flag Parsing System

Custom flag parsing (namespace `flags`) supports:
- Boolean flags: `--flag` or `--no-flag`
- Integer/string values: `--flag=value` or `--flag value`
- Multiple values: `--flag val1 val2 val3`

#### Execution Modes

**1. Single Program Execution** (`--run <program>`):
```bash
bin/main --lang bff --run "[>+<-]" --run_steps 1000 --debug
```
- Executes one program in isolation
- Displays step-by-step execution trace with `--debug`
- Useful for debugging and understanding language semantics

**2. Evolutionary Simulation** (default):
```bash
bin/main --lang bff_noheads --num 4096 --max_epochs 1000
```
- Runs full population evolution
- Generates statistics and optional visualizations
- Supports checkpointing and logging

#### Key Simulation Parameters

**Population & Language**:
- `--lang <name>` - Which language to use (e.g., `bff_noheads`, `forth`, `subleq`)
- `--num <count>` - Number of programs in soup (default: 131,072)

**Evolution**:
- `--mutation_prob <uint32>` - Mutation probability numerator (denominator: 2^30)
  - Default: 262,144 (≈ 1/4096 per byte, or ~1/(64×64) per program)
- `--seed <int>` - Random seed for reproducibility
- `--zero_init` - Initialize programs with zeros instead of random bytes

**Stopping Criteria**:
- `--max_epochs <int>` - Maximum number of epochs before halting
- `--stopping_bpb <float>` - Stop when brotli compression reaches bits-per-byte threshold
- `--stopping_selfrep_count <int>` - Stop when N self-replicators are found

**Analysis**:
- `--eval_selfrep` - Enable self-replication detection (computationally expensive)
- `--callback_interval <int>` - Frequency of statistics callbacks (default: 128 epochs)

**I/O**:
- `--log <path>` - Write CSV log of statistics
- `--checkpoint_dir <dir>` - Directory for saving simulation state
- `--load <path>` - Resume from checkpoint file
- `--save_interval <int>` - Epochs between automatic saves

**Interaction Patterns**:
- `--permute_programs` - Shuffle program pairs each epoch (default: true)
- `--fixed_shuffle` - Use deterministic shuffling pattern
- `--interaction_pattern <file>` - Load custom interaction graph

### Visualization

The simulation can generate real-time visualizations as PPM image sequences:

#### 1D Visualization (`--draw_to <dir>`)

Programs displayed as vertical columns, bytes as colored pixels:
```bash
bin/main --lang bff_noheads --num 1024 --draw_to output/1d/
```

**Format**:
- Each column: one program (64 pixels tall)
- Each pixel: one byte (color from `InitByteColors()`)
- Frame sequence: one PPM file per epoch
- Enables tracking of program evolution over time

**Use Cases**:
- Visualizing program diversity
- Identifying patterns and structures
- Creating time-lapse videos of evolution

#### 2D Grid Visualization (`--draw_to_2d <dir>`)

Programs arranged in a 2D spatial grid:
```bash
bin/main --lang bff_noheads --num 4096 --draw_to_2d output/2d/
```

**Requirements**:
- Number of programs must be a perfect square (e.g., 1024, 4096, 16384)
- Each program rendered as an 8×8 pixel block

**Format**:
- Grid layout: √N × √N programs
- Each program: 8×8 pixel grid (64 bytes mapped to positions)
- Useful for spatial interaction patterns

**Color Mapping**:
- Defined by `Language::InitByteColors()` - returns RGB triplets for each byte value (0-255)
- BFF: Different colors for operations (loops, moves, inc/dec, etc.)
- Forth: Colors for stack ops, memory ops, constants, jumps

### Python Bindings

[cubff_py.cc](cubff_py.cc) exposes the C++ simulation engine to Python via pybind11:

#### Core Classes

**`SimulationParams`** - Configuration for simulation:
```python
import cubff

params = cubff.SimulationParams()
params.num_programs = 4096
params.mutation_prob = 1 << 18
params.seed = 42
params.eval_selfrep = True
params.callback_interval = 10
```

**`SimulationState`** - Read-only simulation output:
```python
def callback(state: cubff.SimulationState):
    print(f"Epoch {state.epoch}: {state.mops_s:.2f} MOps/s")
    print(f"Entropy H0: {state.h0:.3f}, Brotli: {state.brotli_bpb:.3f}")
    print(f"Self-replicators: {sum(1 for s in state.replication_per_prog if s >= 5)}")
```

**Attributes**:
- `soup` - All program bytes as `bytes` object
- `epoch` - Current epoch number
- `total_ops` - Cumulative operation count
- `mops_s` - Millions of operations per second
- `brotli_bpb` - Bits per byte (compression ratio)
- `h0` - Shannon entropy
- `higher_entropy` - H0 minus brotli compression
- `replication_per_prog` - Self-replication scores per program

#### Language Interface

**`GetLanguage(name)`** - Get language by name:
```python
lang = cubff.GetLanguage("bff_noheads")

# Run full simulation
lang.RunSimulation(params, initial_soup, callback)

# Run single program
output = lang.RunSingleProgram("[>+<-]", max_steps=1000, debug=True)

# Parse program to bytes
program_bytes = lang.Parse("[>+<-]")

# Evaluate self-replication
score = lang.EvalSelfrep(program_str, epoch=0, seed=123, debug=False)
```

#### Utilities

**Constants**:
- `cubff.kSelfrepThreshold` - Self-replication detection threshold (5)

**Vector Types**:
- `cubff.VectorUint8()` - For byte arrays
- `cubff.VectorUint32()` - For indices and counts

**Color Reset**:
- `cubff.ResetColors()` - Reset terminal color codes after debug output

#### Example Usage

See [cubff_example.py](cubff_example.py) for a complete working example.

**Analysis Scripts** (in `python/` directory):
- [bff_interpreter.py](python/bff_interpreter.py) - Pure Python BFF emulator
- [analyse_soup.py](python/analyse_soup.py) - Parse and visualize soup contents
- [find_selfrep_parents.py](python/find_selfrep_parents.py) - Trace ancestry of self-replicators
- [selfrep_spawning.py](python/selfrep_spawning.py) - Analyze emergence statistics
- [time_to_sr.py](python/time_to_sr.py) - Measure time to first self-replicator

## Common Development Tasks

### Adding a New Language

1. Create language implementation in `<name>.inc.h` (follow `bff.inc.h` structure)
2. Define a struct with static methods: `name()`, `Evaluate()`, `PrintProgram()`, `Parse()`, `InitByteColors()`, `GetOpKind()`
3. Create `<name>.cu` that includes your header
4. Add to CI workflow in [.github/workflows/pull_request.yml](.github/workflows/pull_request.yml)
5. Generate test data: `./bin/main --lang <name> --max_epochs 256 --disable_output --log testdata/<name>.txt --seed 10248`

### Running a Simulation

Basic:
```bash
bin/main --lang bff_noheads
```

With specific parameters:
```bash
bin/main --lang bff_noheads --num 4096 --max_epochs 1000 --seed 42 --log results.csv
```

### Running a Single Program

```bash
bin/main --lang bff --run "<program_string>" --run_steps 1000 --debug
```

## Code Organization

- `main.cc` - CLI entry point and flag parsing
- `common.h` - shared types, interfaces, and registration
- `common.cc` - language registry implementation
- `common_language.h` - simulation engine and CUDA/CPU abstraction
- `*.inc.h` - language implementations (BFF, Forth)
- `*.cu` - language variant definitions
- `cubff_py.cc` - Python bindings
- `test.sh` - test harness
- `testdata/` - ground truth test data

## Statistics and Metrics

The simulation tracks multiple metrics for analyzing evolutionary dynamics:

### Entropy Measures

**Shannon Entropy (H0)**:
- Measures byte distribution uniformity in the soup
- Range: 0 (all same byte) to 8 (uniform distribution)
- Higher values indicate more diverse programs

**Higher Entropy**:
- Calculated as: H0 - brotli_bpb
- Represents "meaningful" diversity beyond randomness
- Positive values suggest structured complexity

### Compression Metrics

**Brotli Compression (bits-per-byte)**:
- Measures compressibility of the entire soup
- Lower values indicate more structure/patterns
- Used as stopping criterion via `--stopping_bpb`
- Typical evolution: starts ~8 bpb (random), drops to ~2-4 bpb (structured)

### Frequency Analysis

**Frequent Bytes**: Top 10 most common bytes with percentages
**Uncommon Bytes**: Top 10 rarest bytes with percentages

Useful for understanding which operations dominate in evolved programs.

### Performance Metrics

- **MOps/s**: Millions of operations per second (throughput)
- **Total Operations**: Cumulative count since simulation start
- **Operations Per Run**: Average ops executed per program interaction
- **Elapsed Time**: Wall-clock time in seconds

### Self-Replication Metrics

- **Replication Scores**: Per-program scores (0-64 bytes matching)
- **Self-Replicator Count**: Programs with score ≥ `kSelfrepThreshold`
- **Ancestry Tracking**: Requires checkpoint history for lineage analysis

## Important Constants

Located in [common_language.h](common_language.h):

**Program Execution**:
- `kSingleTapeSize = 64` - Bytes per program tape
- `kMaxSteps = 8192` - Maximum execution steps per interaction
- `kWarpSize = 32` - CUDA threads per block (CPU: OpenMP threads)

**Self-Replication Testing**:
- `kSelfrepThreshold = 5` - Minimum matching bytes for self-replication classification
- `kNumIters = 13` - Test iterations with noise injection
- `kNumExtraGens = 4` - Extra generations per iteration

**Default Parameters**:
- Default soup size: 131,072 programs (128K)
- Default mutation probability: 262,144 / 2^30 ≈ 1/4096 per byte
- Default callback interval: 128 epochs

## Technical References

### CUDA Programming

The CUDA implementation uses modern NVIDIA GPU programming techniques:

**Memory Management**:
- Device memory allocation via `cudaMalloc` / `cudaFree`
- Host-device transfers with `cudaMemcpy` (synchronous) and `cudaMemcpyAsync` (asynchronous)
- Shared memory for intra-block communication
- Coalesced memory accesses for optimal bandwidth (aligned, contiguous accesses)

**Kernel Execution Model**:
- Grid-block-thread hierarchy for massive parallelism
- Typical configuration: `(num_programs/32, 32)` grid layout
- Warp-based execution (32 threads execute in lockstep)
- Each thread processes one program pair interaction

**Optimization Techniques**:
- **Coalesced memory access**: Threads access contiguous memory locations
- **Shared memory usage**: Fast on-chip memory for inter-thread communication
- **Occupancy optimization**: Balance registers, shared memory, and thread count
- **Minimal divergence**: Avoid branch divergence within warps when possible

**CUDA Best Practices Applied**:
- Minimize host-device transfers (batch operations)
- Use asynchronous operations for overlap
- Align memory accesses to cache line boundaries
- Utilize __restrict__ for pointer aliasing hints

**References**:
- [NVIDIA CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/)
- [CUDA C Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

### Python-C++ Integration

The Python bindings use pybind11 for seamless interoperability:

**Binding Structure**:
```cpp
PYBIND11_MODULE(cubff, m, py::mod_gil_not_used()) {
    m.doc() = "CUDA-based Brainfuck-like Framework";

    // Expose classes
    py::class_<SimulationParams>(m, "SimulationParams")
        .def(py::init<>())
        .def_readwrite("num_programs", &SimulationParams::num_programs);

    // Expose functions
    m.def("GetLanguage", &GetLanguage, "Get language by name");
}
```

**Key pybind11 Features Used**:
- `py::class_<T>` - Expose C++ classes to Python
- `py::init<>()` - Bind constructors
- `.def()` - Bind member functions with automatic type conversion
- `.def_readwrite()` - Expose public member variables
- `py::arg()` - Named arguments with default values
- `py::bytes` - Zero-copy bytes exchange between C++ and Python

**Type Conversions**:
- Automatic conversion for primitive types (int, float, string)
- `std::vector<T>` ↔ Python list (with `pybind11/stl.h`)
- Custom conversions for simulation state structures
- Efficient byte array handling via `py::bytes`

**Memory Management**:
- Automatic reference counting for Python objects
- Smart pointers for C++ object lifetime management
- Zero-copy data access where possible (e.g., byte buffers)

**References**:
- [pybind11 Documentation](https://pybind11.readthedocs.io/)
- [pybind11 GitHub Repository](https://github.com/pybind/pybind11)
