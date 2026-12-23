#ifndef SRC_GEOMETRY_GEOMETRY_COMPUTATION_H_
#define SRC_GEOMETRY_GEOMETRY_COMPUTATION_H_

#include <math.h>
#include "util.h"
#include "Point.h"
#include "packed_status.h"
#include <float.h>

/*
 *
 * some utility functions for geometry computations
 *
 * */

inline bool collinear(Point &p1, Point &p2, Point &p3)
{
	double a = p1.x * (p2.y - p3.y) +
			   p2.x * (p3.y - p1.y) +
			   p3.x * (p1.y - p2.y);
	return double_zero(a);
}

/*
 * distance related
 * */

inline bool segment_intersect(const Point &a, const Point &b, const Point &c, const Point &d);

inline double point_to_segment_distance(const Point &p, const Point &p1, const Point &p2, bool geography)
{

	double A = double(p.x) - p1.x;
	double B = double(p.y) - p1.y;
	double C = double(p2.x) - p1.x;
	double D = double(p2.y) - p1.y;
	if (geography)
	{
		// Compute the projection in the same units as the distance.
		double lon = degree_per_kilometer_longitude(p.y);
		A /= lon;
		B /= degree_per_kilometer_latitude;
		C /= lon;
		D /= degree_per_kilometer_latitude;
	}

	double dot = A * C + B * D;
	double len_sq = C * C + D * D;
	double param = len_sq > 0 ? std::clamp(dot / len_sq, 0.0, 1.0) : 0.0;
	double dx = A - param * C;
	double dy = B - param * D;
	return sqrt(dx * dx + dy * dy);
}

inline double point_to_segment_sequence_distance(Point &p, Point *vs, size_t seq_len, bool geography)
{
	double mindist = DBL_MAX;
	for (int i = 0; i < seq_len - 1; i++)
	{
		double dist = point_to_segment_distance(p, vs[i], vs[i + 1], geography);
		if (dist < mindist)
		{
			mindist = dist;
		}
	}
	return mindist;
}

inline double segment_to_segment_distance(Point &s1, Point &e1, Point &s2, Point &e2, bool geography)
{
	if (segment_intersect(s1, e1, s2, e2))
	{
		return 0.0;
	}
	double dist1 = point_to_segment_distance(s1, s2, e2, geography);
	double dist2 = point_to_segment_distance(e1, s2, e2, geography);
	double dist3 = point_to_segment_distance(s2, s1, e1, geography);
	double dist4 = point_to_segment_distance(e2, s1, e1, geography);
	return min(dist1, min(dist2, min(dist3, dist4)));
}

inline double segment_sequence_distance(Point *vs1, Point *vs2, size_t s1, size_t s2, bool geography,
	double within_distance = 0.0)
{
	double mindist = DBL_MAX;
	if (s1 < 2 || s2 < 2)
	{
		return mindist;
	}
	for (size_t i = 0; i + 1 < s1; i++)
	{
		for (size_t j = 0; j + 1 < s2; j++)
		{
			if (segment_intersect(vs1[i], vs1[i + 1], vs2[j], vs2[j + 1]))
			{
				return 0.0;
			}
			double dist = point_to_segment_distance(vs1[i], vs2[j], vs2[j + 1], geography);
			if (dist < mindist)
			{
				mindist = dist;
				if(mindist <= within_distance) return mindist;
			}
		}
	}
	double dist = point_to_segment_sequence_distance(vs1[s1 - 1], vs2, s2, geography);
	if (dist < mindist)
	{
		mindist = dist;
	}
	for (size_t i = 0; i < s2; i++)
	{
		dist = point_to_segment_sequence_distance(vs2[i], vs1, s1, geography);
		if (dist < mindist)
		{
			mindist = dist;
		}
	}
	return mindist;
}

inline double segment_to_segment_within_batch(Point *vs1, Point *vs2, size_t s1, size_t s2, double within_distance, bool geography)
{
	return segment_sequence_distance(vs1, vs2, s1, s2, geography, within_distance);
}

/*
 *
 * topology related
 *
 * */

inline int sgn(const double &x)
{
	return x >= 0 ? x ? 1 : 0 : -1;
}

inline bool inter1(double a, double b, double c, double d)
{

	double tmp;
	if (a > b)
	{
		tmp = a;
		a = b;
		b = tmp;
	}
	if (c > d)
	{
		tmp = c;
		c = d;
		d = tmp;
	}
	return max(a, c) <= min(b, d);
}

// checking whether two segments intersect
inline bool segment_intersect(const Point &a, const Point &b, const Point &c, const Point &d)
{
	if (c.cross(a, d) == 0 && c.cross(b, d) == 0)
		return inter1(a.x, b.x, c.x, d.x) && inter1(a.y, b.y, c.y, d.y);
	return sgn(a.cross(b, c)) != sgn(a.cross(b, d)) &&
		   sgn(c.cross(d, a)) != sgn(c.cross(d, b));
}

// Each sequence contains segment_count + 1 points.
inline bool segment_intersect_batch(const Point *source_points, const Point *target_points,
	int source_segment_count, int target_segment_count)
{
	for (int i = 0; i < source_segment_count; i++)
	{
		for (int j = 0; j < target_segment_count; j++)
		{
			if (segment_intersect(source_points[i], source_points[i + 1],
				target_points[j], target_points[j + 1]))
			{
				return true;
			}
		}
	}
	return false;
}

/*
 *
 * area related
 *
 */

// Rounding an intersection back to a float Point can leave a gap between two arcs.
struct AreaVertex {
	double x, y;
};

CUDA_HOSTDEV inline AreaVertex interpolate_area_vertex(const Point *vertices, uint32_t edge, double t)
{
	const Point &a = vertices[edge];
	const Point &b = vertices[edge + 1];
	return {a.x + t * (double(b.x) - a.x), a.y + t * (double(b.y) - a.y)};
}

inline uint8_t classifyPixel(double area, double pixelArea, uint8_t bitwidth)
{
	const int count = status_category_count(bitwidth);
	double ratio = area / pixelArea;
	// area calculation has precision error
	if (fabs(ratio - 1.0) < 1e-9)
	{
		// full
		return count - 1;
	}

	if (fabs(ratio) < 1e-9)
	{
		// empty
		return 0;
	}

	int idx = static_cast<int>(ceil(ratio * (count - 2)));
	if (idx >= count)
		idx = count - 1;

	assert(idx < 256);
	return idx;
}

// Eqs. (13) and (15). A pair has its own bins, independent of the two
// reserved single-pixel states. At 8 bits the pair index can reach 512.
CUDA_HOSTDEV inline double within_pair_mean(uint8_t source_fill, double source_area,
	uint8_t target_fill, double target_area, uint8_t bitwidth)
{
	const int count = status_category_count(bitwidth);
	const int bins = 2 * count;
	const int levels = count - 2;
	// Midpoints of the decoded fill intervals, in units of 1 / levels.
	auto midpoint = [levels](uint8_t fill) -> double {
		if(fill == 0) return 0.0;
		if(fill == levels + 1) return levels;
		return fill - 0.5;
	};
	// Aligned cell areas differ by powers of four. Using their ratio keeps
	// exact bin boundaries from rounding up due to the common grid scale.
	const double weight = source_area / target_area;
	const double filled = midpoint(source_fill) * weight + midpoint(target_fill);
	const int bucket = static_cast<int>(ceil(bins * filled / (levels * (weight + 1.0))));
	return (1.0 - static_cast<double>(bucket) / bins) * 0.55;
}

// Eqs. (14), (16) and (19). Use the normalized mean directly to avoid
// recovering it by subtracting nearly equal absolute distances.
template <typename Real>
CUDA_HOSTDEV inline Real calculate_within_probability(Real mean, Real low, Real high, Real threshold)
{
	if(threshold < low) return Real(0);
	if(threshold >= high || mean == Real(0)) return Real(1);

	const Real relative = (threshold - low) / (high - low);
	const Real stddev = mean / Real(3);
	return Real(0.5) * (Real(1) + erf((relative - mean) / (stddev * sqrt(Real(2)))));
}

#endif /* SRC_GEOMETRY_GEOMETRY_COMPUTATION_H_ */
