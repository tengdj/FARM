#ifndef CUDA_UTIL_H_
#define CUDA_UTIL_H_

#include <cuda.h>
#include "../include/util.h"
#include "../include/Box.h"
#include "../include/farm.h"

#include <thrust/device_vector.h>
#ifdef FARM_PROFILE_TOOLS
#include <nvtx3/nvToolsExt.h>
#endif

using coord_t = float;

#define CUDA_SAFE_CALL(call) 										  	  \
	do {																  \
		cudaError_t err = call;											  \
		if (cudaSuccess != err) {										  \
			fprintf (stderr, "Cuda error in file '%s' in line %i : %s.\n",\
					__FILE__, __LINE__, cudaGetErrorString(err) );	      \
			exit(EXIT_FAILURE);											  \
		}																  \
	} while (0);

template <typename T>
void alloc_host_pinned(T** ptr, size_t count, const char* label) {
    if (count == 0) {
        *ptr = nullptr;
        return;
    }
    size_t bytes = count * sizeof(T);
    CUDA_SAFE_CALL(cudaMallocHost((void**)ptr, bytes));
    log("\t%.2f MB\t%s (Host Pinned)", 1.0 * bytes / 1024 / 1024, label);
}

template <typename T>
void alloc_device(T** ptr, size_t count, const char* label) {
    if (count == 0) {
        *ptr = nullptr;
        return;
    }
    size_t bytes = count * sizeof(T);
    CUDA_SAFE_CALL(cudaMalloc((void**)ptr, bytes));
    log("\t%.2f MB\t%s (Device)", 1.0 * bytes / 1024 / 1024, label);
}

template <typename T>
void free_pinned(T*& ptr) {
    if (ptr) CUDA_SAFE_CALL(cudaFreeHost(ptr));
    ptr = nullptr;
}

using GpuPair = std::pair<uint32_t, uint32_t>;
using GpuBatch = void (*)(query_context *, GpuPair *, size_t, size_t);
void run_gpu_batches(query_context *ctx, GpuBatch run);

struct ScratchOverflow {
    const char *stage;
};

// Per-attempt allocations must be released before retrying a smaller batch.
class BatchMemory {
    std::vector<void *> allocations;
public:
    BatchMemory() = default;
    BatchMemory(const BatchMemory &) = delete;
    BatchMemory &operator=(const BatchMemory &) = delete;
    ~BatchMemory() {
        for(void *ptr : allocations){
            if(ptr) CUDA_SAFE_CALL(cudaFree(ptr));
        }
    }

    template<typename T>
    T *allocate(size_t count) {
        allocations.push_back(nullptr);
        cudaError_t status = cudaMalloc(&allocations.back(), count * sizeof(T));
        if(status == cudaErrorMemoryAllocation){
            allocations.pop_back();
            cudaGetLastError();
            throw std::bad_alloc();
        }
        CUDA_SAFE_CALL(status);
        return static_cast<T *>(allocations.back());
    }
};

// Annotate host launch ranges. Nsight correlates them with GPU work without
// inserting stream synchronizations between phases.
class NvtxRange {
public:
    NvtxRange(const NvtxRange&) = delete;
    NvtxRange& operator=(const NvtxRange&) = delete;

#ifdef FARM_PROFILE_TOOLS
    explicit NvtxRange(const char *name) { nvtxRangePushA(name); }
    ~NvtxRange() { nvtxRangePop(); }

    void next(const char *name) {
        nvtxRangePop();
        nvtxRangePushA(name);
    }
#else
    explicit NvtxRange(const char *) {}
    void next(const char *) {}
#endif
};

inline void check_execution(){
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess){
		log(cudaGetErrorString(err));
	}
}

inline void check_execution(string name){
	cudaError_t err = cudaGetLastError();
	if (err != cudaSuccess){
		fprintf(stderr, "%s launch failed: %s\n", name.c_str(), cudaGetErrorString(err));
		exit(EXIT_FAILURE);
	}
}

// return the distance of two segments

const static double degree_per_meter_latitude_cuda = 360.0/(40076.0*1000);

__device__
inline double degree_per_meter_longitude_cuda(double latitude){
	return 360.0/(sin((90-abs(latitude))*PI/180)*40076.0*1000.0);
}

__device__
inline double distance(const double x1, const double y1, const double x2, const double y2){
	double dx = x1-x2;
	double dy = y1-y2;
	dx = dx/degree_per_meter_longitude_cuda(y1);
	dy = dy/degree_per_meter_latitude_cuda;
	return sqrt(dx*dx+dy*dy);
}

__device__
inline uint getpid1(size_t z){
    size_t w = floor((sqrt(8.0 * z + 1) - 1)/2);
    size_t t = (w*w + w) / 2;
    uint y = (uint)(z - t);
    uint x = (uint)(w - y);
    return x;
}

__device__
inline uint getpid2(size_t z){
    size_t w = floor((sqrt(8.0 * z + 1) - 1)/2);
    size_t t = (w*w + w) / 2;
    uint y = (uint)(z - t);
    return y;
}

__device__
inline uint64_t d_MurmurHash2_x64( const void * key, int len, uint32_t seed ){
    const uint64_t m = 0xc6a4a7935bd1e995;
    const int r = 47;

    uint64_t h = seed ^ (len * m);

    const uint64_t * data = (const uint64_t *)key;
    const uint64_t * end = data + (len/8);

    while(data != end)
    {
        uint64_t k = *data++;

        k *= m;
        k ^= k >> r;
        k *= m;

        h ^= k;
        h *= m;
    }

    const uint8_t * data2 = (const uint8_t*)data;

    switch(len & 7)
    {
        case 7: h ^= ((uint64_t)data2[6]) << 48;
        case 6: h ^= ((uint64_t)data2[5]) << 40;
        case 5: h ^= ((uint64_t)data2[4]) << 32;
        case 4: h ^= ((uint64_t)data2[3]) << 24;
        case 3: h ^= ((uint64_t)data2[2]) << 16;
        case 2: h ^= ((uint64_t)data2[1]) << 8;
        case 1: h ^= ((uint64_t)data2[0]);
            h *= m;
    };

    h ^= h >> r;
    h *= m;
    h ^= h >> r;

    return h;
}

__device__ __forceinline__ int binary_search_count(const double *arr, uint32_t start, uint32_t end, double target)
{
	int count = 0;
	uint32_t left = start;
	uint32_t right = end;

	// while (left < right)
	// {
	// 	uint32_t mid = (left + right) / 2;
	// 	if (arr[mid] <= target)
	// 	{
	// 		count = mid - start + 1;
	// 		left = mid + 1;
	// 	}
	// 	else
	// 	{
	// 		right = mid;
	// 	}
	// }

    while(left < right && arr[left] < target){
        count ++;
        left ++;
    }

	return count;
}

__device__
inline uint float_to_uint(float xy) {
//    uint ret = 0;
//    if(xy<0){
//        ret = 10000000;
//        xy = 0-xy;
//    }
////        uint inte = (uint)xy;
////        uint decimals = (xy - inte)*10000;
//    ret += (uint)(xy*10000);
//    return ret;
    xy += 180;
    return (uint)(xy*100000);
}

__device__ inline void gpu_swap(uint32_t &a, uint32_t &b) {
    uint32_t tmp = a;
    a = b;
    b = tmp;
}


template <typename T>
inline void PrintBuffer(T* d_Buffer, uint size){
    T* h_Buffer = new T[size];
    CUDA_SAFE_CALL(cudaMemcpy(h_Buffer, d_Buffer, size * sizeof(T), cudaMemcpyDeviceToHost));

    for (int i = 0; i < size; i++) {
        if constexpr (std::is_fundamental<T>::value) {
            printf("%f ", (float)h_Buffer[i]);
            if ((i + 1) % 10 == 0) printf("\n");
        }else{
            h_Buffer[i].print();
        }
    }
    printf("\n");
}

inline void PrintIntersection(Intersection* d_Buffer, uint size, Point* vertices){
    Intersection* h_Buffer = new Intersection[size];
    CUDA_SAFE_CALL(cudaMemcpy(h_Buffer, d_Buffer, size * sizeof(Intersection), cudaMemcpyDeviceToHost));

    for (int i = 0; i < size; i++) {
        Intersection inter = h_Buffer[i];
        double p_x = (double)vertices[inter.edge_source_id].x + ((double)vertices[inter.edge_source_id+1].x - (double)vertices[inter.edge_source_id].x) * (double)inter.t; 
        double p_y = (double)vertices[inter.edge_source_id].y + ((double)vertices[inter.edge_source_id+1].y - (double)vertices[inter.edge_source_id].y) * (double)inter.t;  

        printf("POINT(%.10lf %.10lf)\t%d\t %u %u %lf %lf\t%d\n", p_x, p_y, inter.pair_id, inter.edge_source_id, inter.edge_target_id, inter.t, inter.u, inter.status);
    }
    printf("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++\n");
}

#endif /* CUDA_UTIL_H_ */
