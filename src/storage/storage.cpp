#include "farm.h"

namespace {
[[noreturn]] void input_error(const char *message)
{
	std::cerr << message << std::endl;
	std::exit(EXIT_FAILURE);
}
}

std::vector<Farm*> load_polygon_wkt(const char* path) {
	std::ifstream infile(path);
	if(!infile) input_error("Cannot open WKT input");
	std::vector<Farm*> objs;
	std::string line;
	while(getline(infile, line)){
		if(line.empty()) continue;
		size_t offset = line.find('(');
		if(offset == std::string::npos) input_error("Expected POLYGON WKT");
		Farm *obj = read_polygon(line.c_str(), offset);
		obj->id = objs.size();
		objs.push_back(obj);
	}
	if(infile.bad() || objs.empty()) input_error("Empty or unreadable WKT input");
	return objs;
}

void dump_to_file(const char *path, char *data, size_t size)
{
	ofstream os;
	os.open(path, ios::out | ios::binary | ios::trunc);
	if(!os) input_error("Cannot open output file");

	os.write(data, size);
	os.close();
}

/*
 * in this file we define the .idl file format
 *
 * */

void dump_polygons_to_file(vector<Farm *> objs, const char *path){
	ofstream os;
	os.open(path, ios::out | ios::binary |ios::trunc);
	if(!os) input_error("Cannot open output file");

	size_t buffer_size = 100*1024*1024;
	char *data_buffer = new char[buffer_size];
	size_t data_size = 0;
	size_t curoffset = 0;
	PolygonMeta *pmeta = new PolygonMeta[objs.size()];
	for(int i=0;i<objs.size();i++){
		Farm *p = objs[i];
		if(p->get_data_size() > buffer_size) input_error("Polygon exceeds output buffer size");
		if(p->get_data_size()+data_size > buffer_size){
			os.write(data_buffer, data_size);
			data_size = 0;
		}
		pmeta[i] = p->get_meta();
		pmeta[i].offset = curoffset;
		data_size += p->encode(data_buffer+data_size);
		curoffset += p->get_data_size();
	}

	// dump the rest polygon data
	if(data_size!=0){
		os.write(data_buffer, data_size);
	}
	// dump the meta data of the polygons
	os.write((char *)pmeta, sizeof(PolygonMeta)*objs.size());
//	for(PolygonMeta &pm:pmeta){
//		printf("%ld\t%d\t%.12f\n", pm.offset, pm.size, pm.mbr.area());
//	}
	size_t bs = objs.size();
	os.write((char *)&bs, sizeof(size_t));
	os.close();
	if(!os) input_error("Failed to write polygon file");
	delete []data_buffer;
	delete []pmeta;
}

MyPolygon *read_polygon_binary_file(ifstream &infile)
{
	size_t num_holes = 0;
	infile.read((char *)&num_holes, sizeof(size_t));

	size_t num_vertices = 0;
	infile.read((char *)&num_vertices, sizeof(size_t));
	if (num_vertices == 0)
	{
		return NULL;
	}
	MyPolygon *poly = new MyPolygon();
	VertexSequence *boundary = poly->get_boundary(num_vertices);
	infile.read((char *)boundary->p, num_vertices * sizeof(Point));
	if (boundary->clockwise())
	{
		boundary->reverse();
	}

	for (int i = 0; i < num_holes; i++)
	{
		infile.read((char *)&num_vertices, sizeof(long));
		assert(num_vertices);
		VertexSequence *vs = new VertexSequence(num_vertices);
		infile.read((char *)vs->p, num_vertices * sizeof(Point));
		if (!vs->clockwise())
		{
			vs->reverse();
		}
		poly->get_holes().push_back(vs);
	}
	return poly;
}

// idx starting from 0
MyPolygon *load_binary_file_single(const char *path, query_context ctx, int idx)
{
	ifstream infile;
	infile.open(path, ios::in | ios::binary);

	size_t num_polygons_infile;
	infile.seekg(-sizeof(size_t), infile.end);
	infile.read((char *)&num_polygons_infile, sizeof(size_t));
	assert(idx < num_polygons_infile && "the idx must smaller than the polygon number ");

	PolygonMeta pmeta;
	infile.seekg(-sizeof(size_t) - sizeof(PolygonMeta) * (num_polygons_infile - idx), infile.end);
	infile.read((char *)&pmeta, sizeof(PolygonMeta));

	char *buffer = new char[pmeta.size];

	infile.seekg(pmeta.offset, infile.beg);
	infile.read(buffer, pmeta.size);

	MyPolygon *poly = new MyPolygon();
	poly->decode(buffer);

	delete[] buffer;
	infile.close();
	return poly;
}

typedef struct
{
	ifstream *infile;
	size_t offset;
	size_t poly_size;
	size_t first;
	const PolygonMeta *metadata;
	size_t end;
	size_t load(char *buffer)
	{
		infile->seekg(offset, infile->beg);
		if(!infile->read(buffer, poly_size)) input_error("Incomplete polygon data");
		return poly_size;
	}
} load_holder;

box universe_space(const char *path)
{
	if (!file_exist(path))
	{
		log("%s does not exist", path);
		exit(0);
	}
	struct timeval start = get_cur_time();

	ifstream infile;
	infile.open(path, ios::in | ios::binary);
	size_t num_polygons_infile = 0;
	infile.seekg(0, infile.end);
	// seek to the first polygon
	infile.seekg(-sizeof(size_t), infile.end);
	infile.read((char *)&num_polygons_infile, sizeof(size_t));
	assert(num_polygons_infile > 0 && "the file should contain at least one polygon");

	PolygonMeta *pmeta = new PolygonMeta[num_polygons_infile];
	infile.seekg(-sizeof(size_t) - sizeof(PolygonMeta) * num_polygons_infile, infile.end);
	infile.read((char *)pmeta, sizeof(PolygonMeta) * num_polygons_infile);

	box universe;
	for (size_t i = 0; i < num_polygons_infile; i++)
	{
		universe.update(pmeta[i].mbr);
	}

	return universe;
}

size_t number_of_objects(const char *path)
{
	if (!file_exist(path))
	{
		log("%s does not exist", path);
		exit(0);
	}
	ifstream infile;
	infile.open(path, ios::in | ios::binary);
	size_t num_polygons_infile = 0;
	infile.seekg(0, infile.end);
	// seek to the first polygon
	infile.seekg(-sizeof(size_t), infile.end);
	infile.read((char *)&num_polygons_infile, sizeof(size_t));
	return num_polygons_infile;
}

const size_t buffer_size = 10 * 1024 * 1024;

void *load_unit(void *arg)
{
	query_context *ctx = (query_context *)arg;
	vector<load_holder *> *jobs = (vector<load_holder *> *)ctx->target;
	vector<Farm *> *global_polygons = (vector<Farm *> *)ctx->target2;

	std::vector<char> buffer;
	while (ctx->next_batch(1))
	{
		load_holder *lh = (*jobs)[ctx->index];
		if(buffer.size() < lh->poly_size) buffer.resize(lh->poly_size);
		ctx->global_ctx->lock();
		lh->load(buffer.data());
		ctx->global_ctx->unlock();

		for(size_t index = lh->first; index < lh->end; ++index){
			const PolygonMeta &meta = lh->metadata[index];
			const size_t off = meta.offset - lh->offset;
			size_t header[2];
			memcpy(header, buffer.data() + off, sizeof(header));
			if(header[0]) input_error("Polygons with holes are not supported");
			if(header[1] < 4 || header[1] > INT_MAX || header[1] != meta.num_vertices ||
				meta.size != sizeof(header) + header[1] * sizeof(Point))
				input_error("Invalid polygon vertex count");
			Farm *poly = new Farm();
			poly->decode(buffer.data() + off);
			// Older IDL files did not normalize clockwise exterior rings.
			if(ctx->query_type == QueryType::intersection && poly->get_boundary()->clockwise())
				poly->get_boundary()->reverse();
			if(!tryluck(ctx->sample_rate)){
				delete poly;
				continue;
			}
			box *bounds = poly->getMBB();
			if(ctx->is_within_query() && ctx->geography &&
				(bounds->low[1] < -90.00000001 || bounds->high[1] > 90.00000001 ||
				 bounds->low[0] < -180.00000001 || bounds->high[0] > 180.00000001))
				input_error("Invalid geographic coordinates. Use --planar for Cartesian data.");
			// Keep file order independent of which worker finishes first.
			(*global_polygons)[index] = poly;
		}
	}
	return NULL;
}
vector<Farm *> load_binary_file(const char *path, query_context &global_ctx)
{
	global_ctx.index = 0;
	global_ctx.index_end = 0;
	vector<Farm *> polygons;
	struct timeval start = get_cur_time();
	ifstream infile(path, ios::binary | ios::ate);
	if(!infile){
		cerr << "Cannot open polygon file: " << path << endl;
		exit(EXIT_FAILURE);
	}
	const streamoff file_size = infile.tellg();
	size_t num_polygons_infile = 0;
	infile.seekg(-static_cast<streamoff>(sizeof(size_t)), ios::end);
	if(!infile.read((char *)&num_polygons_infile, sizeof(size_t)) || !num_polygons_infile ||
		num_polygons_infile > (file_size - sizeof(size_t)) / sizeof(PolygonMeta))
		input_error("Invalid polygon file header");
	const size_t data_size = file_size - sizeof(size_t) - sizeof(PolygonMeta) * num_polygons_infile;
	size_t num_polygons = min(num_polygons_infile, global_ctx.max_num_polygons);
	PolygonMeta *pmeta = new PolygonMeta[num_polygons];
	infile.seekg(data_size);
	if(!infile.read((char *)pmeta, sizeof(PolygonMeta) * num_polygons))
		input_error("Incomplete polygon metadata");
	size_t expected_offset = 0;
	for(size_t i = 0; i < num_polygons; ++i){
		if(pmeta[i].offset != expected_offset || pmeta[i].size < 2 * sizeof(size_t) ||
			pmeta[i].size > data_size - expected_offset) input_error("Invalid polygon metadata");
		expected_offset += pmeta[i].size;
	}
	polygons.resize(num_polygons);

	logt("loading %ld polygon from %s", start, num_polygons, path);
	// organizing tasks
	vector<load_holder *> tasks;
	size_t cur = 0;
	while (cur < num_polygons)
	{
		size_t end = cur + 1;
		while (end < num_polygons &&
			   pmeta[end].offset - pmeta[cur].offset + pmeta[end].size < buffer_size)
		{
			end++;
		}
		load_holder *lh = new load_holder();
		lh->infile = &infile;
		lh->offset = pmeta[cur].offset;
		lh->first = cur;
		lh->end = end;
		lh->metadata = pmeta;
		if (end < num_polygons)
		{
			lh->poly_size = pmeta[end].offset - pmeta[cur].offset;
		}
		else
		{
			lh->poly_size = pmeta[end - 1].offset - pmeta[cur].offset + pmeta[end - 1].size;
		}
		tasks.push_back(lh);
		cur = end;
	}

	logt("packed %ld tasks", start, tasks.size());

	global_ctx.target_num = tasks.size();
	global_ctx.run_worker_threads(load_unit, &tasks, &polygons);
	infile.close();
	delete[] pmeta;
	for (load_holder *lh : tasks)
	{
		delete lh;
	}
	polygons.erase(remove(polygons.begin(), polygons.end(), nullptr), polygons.end());
	logt("loaded %ld polygons", start, polygons.size());
	global_ctx.index = 0;
	for(int i = 0; i < polygons.size(); i ++) polygons[i]->id = i; 
	return polygons;
}

void *load_polygons_unit(void *arg)
{
	query_context *ctx = (query_context *)arg;
	vector<load_holder *> *jobs = (vector<load_holder *> *)ctx->target;
	vector<MyPolygon *> *global_polygons = (vector<MyPolygon *> *)ctx->target2;

	char *buffer = new char[buffer_size];
	vector<MyPolygon *> polygons;
	while (ctx->next_batch(1))
	{
		for (int i = ctx->index; i < ctx->index_end; i++)
		{
			load_holder *lh = (*jobs)[i];
			ctx->global_ctx->lock();
			size_t poly_size = lh->load(buffer);
			ctx->global_ctx->unlock();
			size_t off = 0;
			while (off < poly_size)
			{
				MyPolygon *poly = new MyPolygon();
				off += poly->decode(buffer + off);
				if (poly->get_num_vertices() >= 3 && tryluck(ctx->sample_rate))
				{
					polygons.push_back(poly);
					poly->getMBB();
				}
				else
				{
					delete poly;
				}
			}
		}
	}

	delete[] buffer;
	ctx->global_ctx->lock();
	global_polygons->insert(global_polygons->end(), polygons.begin(), polygons.end());
	ctx->global_ctx->unlock();
	polygons.clear();
	return NULL;
}

vector<MyPolygon *> load_polygons_from_path(const char *path, query_context &global_ctx)
{
	global_ctx.index = 0;
	global_ctx.index_end = 0;
	vector<MyPolygon *> polygons;
	if (!file_exist(path))
	{
		log("%s does not exist", path);
		exit(0);
	}
	struct timeval start = get_cur_time();

	ifstream infile;
	infile.open(path, ios::in | ios::binary);
	size_t num_polygons_infile = 0;
	infile.seekg(0, infile.end);
	// seek to the first polygon
	infile.seekg(-sizeof(size_t), infile.end);
	infile.read((char *)&num_polygons_infile, sizeof(size_t));
	assert(num_polygons_infile > 0 && "the file should contain at least one polygon");

	PolygonMeta *pmeta = new PolygonMeta[num_polygons_infile];
	infile.seekg(-sizeof(size_t) - sizeof(PolygonMeta) * num_polygons_infile, infile.end);
	infile.read((char *)pmeta, sizeof(PolygonMeta) * num_polygons_infile);
	// the last one is the end
	size_t num_polygons = min(num_polygons_infile, global_ctx.max_num_polygons);

	logt("loading %ld polygon from %s", start, num_polygons, path);
	// organizing tasks
	vector<load_holder *> tasks;
	size_t cur = 0;
	while (cur < num_polygons)
	{
		size_t end = cur + 1;
		while (end < num_polygons &&
			   pmeta[end].offset - pmeta[cur].offset + pmeta[end].size < buffer_size)
		{
			end++;
		}
		load_holder *lh = new load_holder();
		lh->infile = &infile;
		lh->offset = pmeta[cur].offset;
		if (end < num_polygons)
		{
			lh->poly_size = pmeta[end].offset - pmeta[cur].offset;
		}
		else
		{
			lh->poly_size = pmeta[end - 1].offset - pmeta[cur].offset + pmeta[end - 1].size;
		}
		tasks.push_back(lh);
		cur = end;
	}

	logt("packed %ld tasks", start, tasks.size());

	global_ctx.target_num = tasks.size();
	global_ctx.run_worker_threads(load_polygons_unit, &tasks, &polygons);
	infile.close();
	delete[] pmeta;
	for (load_holder *lh : tasks)
	{
		delete lh;
	}
	logt("loaded %ld polygons", start, polygons.size());
	return polygons;
}

size_t load_polygonmeta_from_file(const char *path, PolygonMeta **pmeta)
{
	ifstream infile;
	infile.open(path, ios::in | ios::binary);
	size_t num_polygons_infile = 0;
	infile.seekg(0, infile.end);
	// seek to the first polygon
	infile.seekg(-sizeof(size_t), infile.end);
	infile.read((char *)&num_polygons_infile, sizeof(size_t));
	assert(num_polygons_infile > 0 && "the file should contain at least one polygon");

	*pmeta = new PolygonMeta[num_polygons_infile];
	infile.seekg(-sizeof(size_t) - sizeof(PolygonMeta) * num_polygons_infile, infile.end);
	infile.read((char *)*pmeta, sizeof(PolygonMeta) * num_polygons_infile);

	return num_polygons_infile;
}

size_t load_mbr_from_file(const char *path, box **mbrs)
{

	if (!file_exist(path))
	{
		log("%s is empty", path);
		exit(0);
	}

	PolygonMeta *pmeta;
	size_t num_polygons = load_polygonmeta_from_file(path, &pmeta);
	*mbrs = new box[num_polygons];
	for (size_t i = 0; i < num_polygons; i++)
	{
		(*mbrs)[i] = pmeta[i].mbr;
	}
	delete[] pmeta;
	return num_polygons;
}

VertexSequence *read_vertices(const char *wkt, size_t &offset, bool clockwise)
{
	skip_space(wkt, offset);
	if(wkt[offset++] != '(') input_error("Expected a polygon ring");
	const char *end = strchr(wkt + offset, ')');
	if(!end) input_error("Unclosed polygon ring");
	const size_t count = 1 + std::count(wkt + offset, end, ',');
	if(count < 4 || count > INT_MAX) input_error("Invalid polygon vertex count");
	VertexSequence *vs = new VertexSequence(count);
	const char *cursor = wkt + offset;
	for(size_t i = 0; i < count; ++i){
		char *next;
		float x = strtof(cursor, &next);
		if(next == cursor || !isfinite(x)) input_error("Invalid polygon coordinate");
		cursor = next;
		float y = strtof(cursor, &next);
		if(next == cursor || !isfinite(y)) input_error("Invalid polygon coordinate");
		vs->p[i] = Point(x, y);
		offset = next - wkt;
		skip_space(wkt, offset);
		if(wkt[offset++] != (i + 1 == count ? ')' : ',')) input_error("Invalid polygon ring");
		cursor = wkt + offset;
	}
	if(vs->p[0] != vs->p[count - 1]) input_error("Polygon ring must be closed");
	if(vs->clockwise() != clockwise) vs->reverse();
	return vs;
}

Farm *read_polygon(const char *wkt, size_t &offset)
{
	skip_space(wkt, offset);
	if(wkt[offset++] != '(') input_error("Expected POLYGON WKT");
	Farm *farm = new Farm();
	farm->set_boundary(read_vertices(wkt, offset, false));
	skip_space(wkt, offset);
	if(wkt[offset] == ',') input_error("Polygons with holes are not supported");
	if(wkt[offset++] != ')') input_error("Unclosed polygon");
	farm->getMBB();
	return farm;
}
