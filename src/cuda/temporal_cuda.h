// AnalogSEG — CUDA temporal backend factory.
#pragma once

#include <memory>

#include "temporal_backend.h"

std::unique_ptr<TemporalBackend> makeCudaTemporalBackend();
// Clears and reports any pending CUDA error (true = no error).
bool segCudaCheck();
