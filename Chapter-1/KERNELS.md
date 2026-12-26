
# Launch Parameters
---

GPU kernels are using  `<<<gridDim, blockDim, Ns, S>>>` , the parameters tell the GPU HOW many threads to run and how to group them.
- **`gridDim` (Number of blocks):** How many thread blocks to launch (`x * y * z`).
- **`blockDim` (Threads per block):** How many threads are inside each block (`x * y * z`).
- **Total threads** = `(blocks) × (threads per block)`.
### Data Types

- **`dim3` (3D):** Used to organize threads like a 1D vector, 2D matrix, or 3D volume (e.g., `dim3 grid(4, 4, 1)` = 16 blocks; `dim3 block(4, 2, 2)` = 16 threads per block).
- **`int` (1D):** A shortcut if you only need a flat 1D layout

### Optional Parameters

- **`Ns` (Dynamic shared memory):**  specifies the number of bytes in shared memory that is dynamically allocated per block for this call in addition to the statically allocated memory.
- **`S`  (cudaStream_t):** specifies the associated stream, is an optional parameter which defaults to 0

# Thread Synchronization
---

- **`cudaDeviceSynchronize()`** forces your CPU to pause and wait until **every thread of every kernel** running on the GPU has completely finished before continuing.
- **`__syncthreads()`** is a checkpoint inside a CUDA kernel that pauses all threads in the same block until every one of them reaches that line, ensuring they don't read or overwrite shared data out of order.
- **`__syncwarp()`** is a checkpoint inside a CUDA kernel that pauses all threads within the same **32-thread warp** until they reach that line, keeping them lined up before they share or read data together.
- why do we even need to synchronize threads? because threads are asynchronous and can be executed in any order. if you have a thread that is dependent on another thread, you need to make sure that the thread that is dependent on the other thread is not executed before the other thread is done.
- For example, if we want to vector multiply the two arrays `a = [1, 2, 3, 4]`, `b = [5, 6, 7, 8]` and store the result in `c`, then add 1 to each element in `c`, we need to ensure all the multiply operations catch up before moving onto adding (following PEDMAS). If we don't sync threads here, there is a possibility that we may get an incorrect output vector where a 1 is added before a multiply.

# Thread Safety
---

- Code that can be executed by multiple threads at the same time without causing bugs, unexpected behavior, or **race conditions**
- **Race Condition:** When one thread finishes early and starts the next task before a slower thread finishes its current work—causing threads to overwrite or read incomplete data.
- To prevent **Race Condition** Use `cudaDeviceSynchronize()` from the CPU side to pause until **all** threads finish.
- **Mental model:** Think of threads racing to a finish line. The barrier forces the faster "winner" threads to wait at the line until the slower ones catch up before starting the next step.

# SIMD/SIMT (Single Instruction, Multiple Threads)
---

- **SIMD (Single Instruction, Multiple Data):** A parallel computing model—commonly used in CPUs—where a **single thread** executes one instruction on multiple data elements simultaneously using wide vector registers.
- **SIMT (Single Instruction, Multiple Threads):** A parallel computing model—used in NVIDIA GPUs—where **multiple independent threads** (grouped into warps of 32) execute the same instruction at the same time, with each thread operating on its own data.

# Math Intrinsic
---

- **Math intrinsic** are fast, GPU-native math instructions (like `logf()`) that trade a tiny bit of precision for much faster execution on the device.

