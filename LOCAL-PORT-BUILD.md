# Local port build recipe (AiBox, 2x RX 6900 XT gfx1030)

Matches production 0211fz prompt speed (E874c: prompt 4K/16K +0.2~0.4%, decode within noise).

```
cmake -S . -B build-mmq -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_ARCHITECTURES=gfx1030 -DSTRATA_ENABLE_HIP=ON \
  -DSTRATA_GEOMETRY=flash_next -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=OFF \
  -DSTRATA_GGML_DIR=<your llama.cpp MMQ build tree> -DCMAKE_HIP_FLAGS=-DGGML_CUDA_MMQ_Y_SCALAR
```

Runtime: `STRATA_EXPERT_I8=0` (upstream i8_expert_rule.hpp defaults gfx1030/1031/1032 to its int8 expert kernels;
on this machine they are ~4% slower than the y-scalar MMQ at 4K prompt, same speed as plain MMQ).

Missing any one of these costs ~4% prompt speed: without PREFILL_MMQ or EXPERT_I8=0 the experts take upstream int8;
without the Y_SCALAR define the MMQ is plain (E874b). Check: IQ3_S MMQ kernels at 159/163 VGPR
(notes/tools/kernel_resources.sh).

(11-18 E882: the first version of this recipe left out STRATA_ENABLE_HIP=ON and the geometry/native-experts options, so it did not configure;
checked against build-mmq/CMakeCache.txt - the only differences left are the ones a build means to make.)
