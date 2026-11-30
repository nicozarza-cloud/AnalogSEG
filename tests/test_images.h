/* Synthetic A/B test frames, identical to reference/dctl_harness/main.c.
   Planar, top-down, TW x TH. Shared by the DCTL harness and the C++ core test. */
#pragma once
#include <math.h>
#define TW_ 320
#define TH_ 180
static void make_test_images(float A[4][TW_ * TH_], float B[4][TW_ * TH_])
{
    for (int y = 0; y < TH_; y++)
        for (int x = 0; x < TW_; x++) {
            int i = y * TW_ + x;
            int ch = ((x / 20) + (y / 20)) & 1;
            float g = (float)y / TH_;
            A[0][i] = 0.15f + 0.35f * ch; A[1][i] = 0.25f + 0.3f * ch + 0.2f * g; A[2][i] = 0.75f; A[3][i] = 1;
            float r = hypotf(x - 200, y - 80) / 120;
            B[0][i] = 0.95f * x / TW_; B[1][i] = 0.55f - 0.3f * r; B[2][i] = 0.25f * y / TH_ + 0.1f * (r < 0.4); B[3][i] = 1;
        }
}
