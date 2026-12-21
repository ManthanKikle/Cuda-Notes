
# Threads
---

Threads are the smallest unit of execution in CUDA, it runs the kernel code simultaneously over thousands or millions of thread, each operating on its own piece of data.
# Blocks
---

A block is a group of threads that can cooperate and share data quickly through shared memory. They can be 1D, 2D and 3D. Threads within a block share memory, Synchronize with each other and cooperate on tasks

# Grid
---

A collection of blocks launched for a single kernal call. Grid is a collection of blocks of threads. When we launch a kernal, you specify the dimensions of the grid, essentially defining how many blocks will be created. It can be 1D, 2D and 3D.

# CUDA Thread Indexing
---

Each thread has an unique identifier which is used to determine its position within the grid and block.

1. `threadIdx` : A 3 component vector (`threadIdx.x`, `threadIdx.y`, `threadIdx.z`) vector that gives the position of thread within its block. Think of it as a 3D coordinate system.
2. `blockDim` : A 3 component vector (`blockDim.x`, `blockDim.y`,  `blockDim.z`) that gives the dimension of the block.
3. `blockIdx` :   A 3 component vector (`blockIdx.x`, `blockIdx.y`, `blockIdx.z` ) this gives the block's position within the grid.
4. `gridDim` :  A 3 component vector (`gridDim.x`, `gridDim.y`, `gridDim.z`) that specifies the dimensions of the grid.

# Calculating Global Thread ID
----

The following formula will be used to compute the global thread ID

```c
int globalThreadId = blockIdx.x * blockDim.x + threadIdx.x;
```

- `blockIdx.x * blockDim.x` gives the staring index of of the current block.
- `threadIdx.x` gives the thread's position within the block.

# Helper type and Functions
---
### dim3

A simple way to specify 3D dimensions, Used for creating grid and block sizes.

```c
dim3 blockSize(16,16,1); // 16x16x1 threads per block
dim3 gridSize(8,8,1); // 8x8x1 blocks in grid
```
### <<<>>>

This is used to launch and configure kernels on the GPUs. It defines the grid and block dimensions, shared memory size, and stream for kernel execution.  Properly configuring these parameters is essential for efficient GPU programming and maximizing performance.

```
addNumbers<<<gridSize, blockSize>>>(a,b, result);
```

`addNumber` is the name of the kernal and `gridSize` and `blockSize` is the size of the grid and the block.


# Memory
---

### cudaMalloc

`cudaMalloc` is a function in CUDA that allocates a specified number of memory in the GPU's memory so that the kernel have space to store and process data. Its just like standard C's malloc but for GPU instead of CPU.

```c
int *device_array;
cudaMalloc(&device_array, size * sizeof(int));
```

### cudaMemcpy

The CPU (Host) and GPU (device) have there own separate physical memory (RAM & VRAM). A GPU kernel cannot directly read variables sitting in the CPU's RAM, and the CPU cannot directly read results in the GPU's VRAM. cudaMemcpy is the function that copies data back and forth between them.

```c
cudaMemcpy(device_array, host_array, size * sizeof(int), cudaMemcpyHostToDevice);
```

- host to device ⇒ CPU to GPU

- device to host ⇒ GPU to CPU

- device to device ⇒ GPU location to different GPU location

- `cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost`, or `cudaMemcpyDeviceToDevice`

- `cudaFree` will free memory on the device

### cudaDeviceSynchronize()

By default, CPU and GPU work together to minimise time but sometimes we need to make CPU wait until all GPU operations are complete. there we use `cudaDeviceSynchronize()`.

- Useful when you need results before continuing
- We will use it while performing benchmarks
- Example:

```c
kernel<<<gridSize, blockSize>>>(data);
cudaDeviceSynchronize();  // Wait for kernel to finish
printf("Kernel completed!");
```


# Theory on Memory
---

1. **Global Memory** is the main memory of gpu which is accessible by all threads, this is slowest but largest in size. Use for data shared across all threads.
2. **Shared Memory** is the memory in a block which is shared by all the threads in a block. Very fast but small in size. Used for data that threads in a block need to share frequently.
3. **Registers** is fastest memory private to each thread, used for local variables.
4. **Constant Memory** Read only memory for all threads. Cached for fast access. Use for data that doesn’t change during kernel execution.
5. **Local Memory** Used when registers are not enough (spilling). These are Avoided if possible.