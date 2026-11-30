#include <math.h>
#define __DEVICE__ static
typedef struct{float x,y;}float2; typedef struct{float x,y,z;}float3; typedef struct{float x,y,z,w;}float4;
static float2 make_float2(float a,float b){float2 r={a,b};return r;}
static float4 make_float4(float a,float b,float c,float d){float4 r={a,b,c,d};return r;}
typedef const float* __TEXTURE__;
extern int TW; static float _tex2D(__TEXTURE__ t,int x,int y){return t[y*TW+x];}
#define _fabs fabsf
#define _floorf floorf
#define _fmaxf fmaxf
#define _fminf fminf
#define _sqrtf sqrtf
#define _sinf sinf
#define _cosf cosf
#define _atan2f atan2f
static float _saturatef(float x){return x<0?0:x>1?1:x;}
extern float TRANSITION_PROGRESS;
#define __CONSTANT__ static const
#define __CONSTANTREF__ const
static float _clampf(float x,float a,float b){return x<a?a:x>b?b:x;}
