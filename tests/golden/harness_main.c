/* DCTL golden harness: like reference/dctl_harness/main.c but parses every UI param.
   Build: python3 conv.py AnalogSEG*.dctl gen.c && gcc -O2 -I. -I.. harness_main.c -lm
   Run:   ./t key=value ... p=0.4 > out.ppm   (binary PPM, top-down) */
#include "gen.c"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "test_images.h"
int TW = TW_;
float TRANSITION_PROGRESS = 0;
static float A0[4][TW_ * TH_], B0[4][TW_ * TH_];
int main(int argc, char** argv)
{
    make_test_images(A0, B0);
    for (int k = 1; k < argc; k++) {
        char* e = strchr(argv[k], '=');
        if (!e) continue;
        *e = 0;
        const char* v = e + 1;
        int hit = 0;
#define F(n) if (!strcmp(argv[k], #n)) { n = (float)atof(v); hit = 1; }
#define I(n) if (!strcmp(argv[k], #n)) { n = atoi(v); hit = 1; }
#define C3(n) if (!strcmp(argv[k], #n)) { sscanf(v, "%f,%f,%f", &n.x, &n.y, &n.z); hit = 1; }
        I(mode) I(pattern) I(reverse) I(repeats) I(curve) I(sdRaster) I(sdStd)
        F(posX) F(posY) F(aspect) F(rotation) F(logoScale) F(soft) F(borderW)
        F(modAmp) F(modFreq) F(modDrift) F(fxAmount) F(fxCycles) F(fieldOff)
        C3(borderCol) C3(dipCol)
        if (!strcmp(argv[k], "p")) { TRANSITION_PROGRESS = (float)atof(v); hit = 1; }
        if (!hit) { fprintf(stderr, "unknown param %s\n", argv[k]); return 2; }
    }
    printf("P6 %d %d 255\n", TW_, TH_);
    for (int y = 0; y < TH_; y++)
        for (int x = 0; x < TW_; x++) {
            float4 o = transition(TW_, TH_, x, y, A0[0], A0[1], A0[2], A0[3], B0[0], B0[1], B0[2], B0[3]);
            float c[3] = {o.x, o.y, o.z};
            for (int j = 0; j < 3; j++) { float q = c[j] < 0 ? 0 : c[j] > 1 ? 1 : c[j]; putchar((int)(q * 255 + .5f)); }
        }
    return 0;
}
