#!/bin/bash
cd /home/ian/Strata-q23
cmake -S engine -B build-fold2 -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.0/lib/llvm/bin/clang++ -DHIP_PLATFORM=amd \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_GEOMETRY=q4_lite -DSTRATA_I8_FOLD=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON \
  -DSTRATA_BUILD_TESTS=ON -DSTRATA_BUILD_CONVERSATION_TESTS=ON -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_PORTABLE=OFF -DSTRATA_WERROR=OFF -DSTRATA_WINDOW_MAX_T=auto \
  -DSTRATA_PLE_FIXTURE_DIR=/home/ian/Strata-q23/engine/bench/micro > build-fold-cmake.log 2>&1 || { echo CMAKE_FAIL; exit 1; }
nice -n 10 cmake --build build-fold2 -j 10 --target strata native_expert_parity native_i8_parity kv_stream_evict_test hip_prefill_expert_paths_bench > build-fold.log 2>&1; echo "BUILD_EXIT=$?" >> build-fold.log
tail -3 build-fold.log
