#pragma once

#include "cuda_util.h"
#include "farm.h"

#define BLOCK_SIZE 256
#define MAX_SIZE 16

struct PixPair
{
	int pixid_a = 0;
	int pixid_b = 0;
	int pair_id = 0;
};

struct Task
{
    uint s_start = 0;
    uint t_start = 0;
    // Segment counts; each task range contains length + 1 vertices.
    uint s_length = 0;
    uint t_length = 0;
    int pair_id = 0;
};

using TaskCount = unsigned long long;

// One reservation per sequence pair. An oversized product only needs to
// signal overflow. The producer exits on its first failed reservation.
__device__ __forceinline__ uint reserve_tasks(TaskCount *size, uint capacity,
                                             uint source_chunks, uint target_chunks)
{
    const TaskCount count = min(TaskCount(source_chunks) * target_chunks, TaskCount(capacity) + 1);
    const TaskCount begin = atomicAdd(size, count);
    return begin + count <= capacity ? uint(begin) : capacity;
}

inline uint read_task_count(TaskCount *device_count, uint capacity)
{
    TaskCount count;
    CUDA_SAFE_CALL(cudaMemcpy(&count, device_count, sizeof(count), cudaMemcpyDeviceToHost));
    if(count > capacity) throw ScratchOverflow{"expanded tasks"};
    return static_cast<uint>(count);
}

__device__ __forceinline__ float atomicMinFloat(float* address, float val) {
    int* address_as_int = (int*)address;
    int old = *address_as_int;
    int expected;
    
    do {
        expected = old;
        int new_val;
        if (__int_as_float(expected) <= val) {
            break;
        }
        new_val = __float_as_int(val);
        old = atomicCAS(address_as_int, expected, new_val);
    } while (old != expected);
    return __int_as_float(old);
}

__device__ __forceinline__ int gpu_get_id(int x, int y, int dimx)
{
	return y * dimx + x;
}

// from id to pixel x
__device__ __forceinline__ int gpu_get_x(int id, int dimx)
{
	return id % dimx;
}

// from id to pixel y
__device__ __forceinline__ int gpu_get_y(int id, int dimx, int dimy)
{
	assert((id / dimx) < dimy);
	return id / dimx;
}

__device__ __forceinline__ int gpu_double_to_int(double val)
{
    int vi = (int)val; 
    double diff = abs(1.0 * (vi + 1) - val);
    int adjust = (diff < 0.00000001); 
    return vi + adjust; 
}

__device__ __forceinline__ int gpu_get_offset_x(double s_xval, double t_xval, double step_x, int dimx)
{
	int x = gpu_double_to_int((t_xval - s_xval) / step_x);
	return min(max(x, 0), dimx - 1);
}

__device__ __forceinline__ int gpu_get_offset_y(double s_yval, double t_yval, double step_y, int dimy)
{
	int y = gpu_double_to_int((t_yval - s_yval) / step_y);
	return min(max(y, 0), dimy - 1);
}

__device__ __forceinline__ uint8_t gpu_get_fullness(
	const uint8_t *status, uint32_t start, int id, uint8_t bitwidth,
	uint32_t byte_offset = 0)
{
	return read_packed_status(status + start + byte_offset,
		static_cast<uint32_t>(id), bitwidth);
}

__device__ __forceinline__ PartitionStatus gpu_show_status(
	const uint8_t *status, uint32_t start, int id, uint8_t bitwidth,
	uint32_t byte_offset = 0)
{
	const uint8_t st = gpu_get_fullness(
		status, start, id, bitwidth, byte_offset);
	return static_cast<PartitionStatus>(
		(st > 0) + (st >= status_max_value(bitwidth)));
}

__device__ __forceinline__ box gpu_get_pixel_box(int x, int y, double bx_lowx, double bx_lowy, double step_x, double step_y)
{
	double lowx = bx_lowx + x * step_x;
	double lowy = bx_lowy + y * step_y;
	double highx = bx_lowx + (x + 1) * step_x;
	double highy = bx_lowy + (y + 1) * step_y;

	return box(lowx, lowy, highx, highy);
}

struct FloatBox
{
    float low_x;
    float low_y;
    float high_x;
    float high_y;
};

__device__ __forceinline__ FloatBox make_float_pixel_box(int x, int y, const RasterInfo &info)
{
    // Round outwards only after computing both bounds. Shrinking a cell can
    // discard a pair whose true distance equals the inclusive threshold.
    const box bounds = gpu_get_pixel_box(x, y, info.mbr.low[0], info.mbr.low[1],
        info.step_x, info.step_y);
    return {__double2float_rd(bounds.low[0]), __double2float_rd(bounds.low[1]),
            __double2float_ru(bounds.high[0]), __double2float_ru(bounds.high[1])};
}

__device__ __forceinline__ float float_box_min_distance_sq(
    const FloatBox &source, const FloatBox &target, float inv_latitude, float inv_longitude)
{
    float dx = fmaxf(fmaxf(target.low_x - source.high_x, source.low_x - target.high_x), 0.0f);
    float dy = fmaxf(fmaxf(target.low_y - source.high_y, source.low_y - target.high_y), 0.0f);
    dx *= inv_longitude;
    dy *= inv_latitude;
    return fmaf(dx, dx, dy * dy);
}

__device__ __forceinline__ float float_box_max_distance_sq(
    const FloatBox &source, const FloatBox &target, float inv_latitude, float inv_longitude)
{
    float dx = (fmaxf(source.high_x, target.high_x) - fminf(source.low_x, target.low_x)) * inv_longitude;
    float dy = (fmaxf(source.high_y, target.high_y) - fminf(source.low_y, target.low_y)) * inv_latitude;
    return fmaf(dx, dx, dy * dy);
}

__device__ __forceinline__ bool gpu_box_contains_point(const box& bx, const Point& p)
{
    return p.x >= bx.low[0] && p.x <= bx.high[0] &&
           p.y >= bx.low[1] && p.y <= bx.high[1];
}

__device__ inline bool gpu_contain_point(
    uint32_t poly_idx,
    Point p,
    const FarmOffset* __restrict__ farm_offset,
    const RasterInfo* __restrict__ info,
    const uint8_t* __restrict__ status,
    const uint32_t* __restrict__ es_offset,
    const EdgeSeq* __restrict__ edge_sequences,
    const Point* __restrict__ vertices,
    const uint32_t* __restrict__ gridline_offset,
    const double* __restrict__ gridline_nodes,
    uint8_t bitwidth)
{
    const RasterInfo raster = info[poly_idx];
    if (!gpu_box_contains_point(raster.mbr, p)) {
        return false;
    }

    const FarmOffset offset = farm_offset[poly_idx];
    const int xoff = gpu_get_offset_x(raster.mbr.low[0], p.x, raster.step_x, raster.dimx);
    const int yoff = gpu_get_offset_y(raster.mbr.low[1], p.y, raster.step_y, raster.dimy);
    const int pix_id = gpu_get_id(xoff, yoff, raster.dimx);

    const PartitionStatus st = gpu_show_status(status, offset.status_start, pix_id, bitwidth);
    if (st == IN) {
        return true;
    }
    if (st == OUT) {
        return false;
    }

    bool ret = false;
    const box pix_box = gpu_get_pixel_box(
        xoff, yoff,
        raster.mbr.low[0], raster.mbr.low[1],
        raster.step_x, raster.step_y
    );

    const uint32_t sequence_start = (es_offset + offset.offset_start)[pix_id];
    const uint32_t sequence_end = (es_offset + offset.offset_start)[pix_id + 1];
    for (uint32_t i = sequence_start; i < sequence_end; i++) {
        const EdgeSeq edges = (edge_sequences + offset.edge_sequences_start)[i];
        for (uint32_t k = 0; k < edges.length; k++) {
            const Point v1 = (vertices + offset.vertices_start)[edges.start + k];
            const Point v2 = (vertices + offset.vertices_start)[edges.start + k + 1];

            if ((v1.y >= p.y) != (v2.y >= p.y)) {
                const double int_x = (v2.x - v1.x) * (p.y - v1.y) / (v2.y - v1.y) + v1.x;
                if (p.x <= int_x && int_x <= pix_box.high[0]) {
                    ret = !ret;
                }
            }
        }
    }

    // No crossing nodes lie past the rightmost column.
    if (xoff + 1 == raster.dimx) return ret;
    const uint32_t gridline_start = offset.gridline_offset_start;
    const uint32_t node_start = (gridline_offset + gridline_start)[xoff + 1];
    const uint32_t node_end = (gridline_offset + gridline_start)[xoff + 2];
    const int nc = binary_search_count((gridline_nodes + offset.gridline_nodes_start), node_start, node_end, p.y);

    return ret ^ (nc & 1);
}

// distance related

__device__ __forceinline__ float gpu_degree_per_kilometer_longitude(
	float latitude, const float *__restrict__ degree_per_kilometer_longitude_arr){
	float absla = fabsf(latitude);
	// assert(absla<=90.0);
	if(absla >= 90.0f){
		absla = 89.9f;
	}
	return degree_per_kilometer_longitude_arr[static_cast<int>(absla * 10.0f)];
}


__device__ __forceinline__ float gpu_point_to_segment_distance(const Point &p, const Point &p1, const Point &p2, float *degree_per_kilometer_latitude, float *degree_per_kilometer_longitude_arr)
{
    const float lon = gpu_degree_per_kilometer_longitude(p.y, degree_per_kilometer_longitude_arr);
    float A = (p.x - p1.x) / lon;
    float B = (p.y - p1.y) / *degree_per_kilometer_latitude;
    float C = (p2.x - p1.x) / lon;
    float D = (p2.y - p1.y) / *degree_per_kilometer_latitude;

    float dot = A * C + B * D;
    float len_sq = C * C + D * D;
    
    float param = len_sq > 0.0f ? dot / len_sq : 0.0f;
    
    param = max(0.0, min(1.0, param));
    
    float dx = A - param * C;
    float dy = B - param * D;

    return sqrt(dx * dx + dy * dy);
}

__device__ __forceinline__ float gpu_point_to_segment_within_batch(Point &p, Point *vs, size_t seq_len, float *degree_per_kilometer_latitude, float *degree_per_kilometer_longitude_arr, float within_distance)
{
	float mindist = FLT_MAX;

	for (int i = 0; i < seq_len - 1; i++)
	{
		float dist = gpu_point_to_segment_distance(p, vs[i], vs[i + 1], degree_per_kilometer_latitude, degree_per_kilometer_longitude_arr);
		mindist = min(mindist, dist);
		if (mindist <= within_distance)
		{
			return mindist;
		}
	}

    return mindist;
}

__device__ __forceinline__ bool gpu_segment_intersect(Point a, Point b, Point c, Point d);

__device__ __forceinline__ float gpu_segment_to_segment_within_batch(Point *vs1, Point*vs2, size_t s1, size_t s2, float *degree_per_kilometer_latitude, float *degree_per_kilometer_longitude_arr, float within_distance)
{
	float mindist = FLT_MAX;
	if (s1 < 2 || s2 < 2)
	{
		return mindist;
	}
	for (size_t i = 0; i + 1 < s1; i++)
	{
		for (size_t j = 0; j + 1 < s2; j++)
		{
			if (gpu_segment_intersect(vs1[i], vs1[i + 1], vs2[j], vs2[j + 1]))
			{
				return 0.0f;
			}
			float dist = gpu_point_to_segment_distance(vs1[i], vs2[j], vs2[j + 1], degree_per_kilometer_latitude, degree_per_kilometer_longitude_arr);
			if (dist < mindist)
			{
				mindist = dist;
			}
			if (mindist <= within_distance)
			{
				return mindist;
			}
		}
	}
	float dist = gpu_point_to_segment_within_batch(vs1[s1 - 1], vs2, s2, degree_per_kilometer_latitude, degree_per_kilometer_longitude_arr, within_distance);
	if (dist <= within_distance)
	{
		return dist;
	}
	if (dist < mindist)
	{
		mindist = dist;
	}
	for (size_t i = 0; i < s2; i++)
	{
		dist = gpu_point_to_segment_within_batch(vs2[i], vs1, s1, degree_per_kilometer_latitude, degree_per_kilometer_longitude_arr, within_distance);
		if (dist <= within_distance)
		{
			return dist;
		}
		if (dist < mindist)
		{
			mindist = dist;
		}
	}
	return mindist;
}

// intersection related

__device__ __forceinline__ float cross_product(Point a, Point b, Point c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

__device__ __forceinline__ bool is_on_segment(Point p, Point a, Point b) {
    return p.x >= fminf(a.x, b.x) && p.x <= fmaxf(a.x, b.x) &&
           p.y >= fminf(a.y, b.y) && p.y <= fmaxf(a.y, b.y);
}

__device__ __forceinline__ bool gpu_segment_intersect(Point a, Point b, Point c, Point d) {
    if (fmaxf(a.x, b.x) < fminf(c.x, d.x) || fmaxf(c.x, d.x) < fminf(a.x, b.x) ||
        fmaxf(a.y, b.y) < fminf(c.y, d.y) || fmaxf(c.y, d.y) < fminf(a.y, b.y)) {
        return false;
    }

    float cp1 = cross_product(a, b, c);
    float cp2 = cross_product(a, b, d);
    float cp3 = cross_product(c, d, a);
    float cp4 = cross_product(c, d, b);

    if (((cp1 > 0 && cp2 < 0) || (cp1 < 0 && cp2 > 0)) &&
        ((cp3 > 0 && cp4 < 0) || (cp3 < 0 && cp4 > 0))) {
        return true;
    }

    if (cp1 == 0 && is_on_segment(c, a, b)) return true;
    if (cp2 == 0 && is_on_segment(d, a, b)) return true;
    if (cp3 == 0 && is_on_segment(a, c, d)) return true;
    if (cp4 == 0 && is_on_segment(b, c, d)) return true;

    return false;
}

__device__ inline double gpu_decode_fullness(
	uint8_t fullness, double pixelArea, uint8_t bitwidth, bool isLow)
{
	const int category_count = status_category_count(bitwidth);
	if (fullness == 0)
    {
        return 0.0f;
    }
    else if (fullness == category_count - 1)
    {
        return pixelArea;
    }
    else
    {
        return (double)(fullness - (uint8_t)isLow) / (category_count - 2) * pixelArea;
    }
}
