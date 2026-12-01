// Lets g++ parse the generated MSL (Linux syntax check only; not a Metal emulator).
#define __METAL_VERSION__ 300
#include <cmath>
#include <cstdint>
using namespace std;
#define kernel
#define device
#define constant const
#define thread
typedef unsigned int uint;
struct uint2 { uint x, y; };
