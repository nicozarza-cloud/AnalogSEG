// Dumps a custom map built by the plugin's loader: dump_custom <image> <logo|gradient> <size> <threshold> <invert> <out.txt>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "custom_map.h"

int main(int argc, char** argv)
{
    if (argc < 7) { std::fprintf(stderr, "usage\n"); return 2; }
    CustomMapOptions o;
    o.kind = std::strcmp(argv[2], "logo") == 0 ? CUST_LOGO : CUST_GRAD;
    o.size = std::atoi(argv[3]);
    o.threshold = (float)std::atof(argv[4]);
    o.invert = std::atoi(argv[5]) != 0;
    std::string err;
    auto m = getCustomMap(argv[1], o, &err);
    if (!m) { std::fprintf(stderr, "error: %s\n", err.c_str()); return 1; }
    FILE* f = std::fopen(argv[6], "w");
    std::fprintf(f, "%d %d %d %.8g %.8g\n", m->kind, m->w, m->h, m->range, m->minv);
    for (float v : m->data) std::fprintf(f, "%.7g\n", v);
    std::fclose(f);
    return 0;
}
