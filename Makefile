NVCC           ?= nvcc
CXX            ?= g++
# Auto-filter default CUDA architectures against the installed NVCC release (override with XQ_CUDA_ARCHS=... or VTQ_CUDA_ARCHS=... or CUDA_ARCH=sm_XX)
ifeq ($(origin XQ_CUDA_ARCHS),undefined)
  ifneq ($(origin VTQ_CUDA_ARCHS),undefined)
    XQ_CUDA_ARCHS := $(VTQ_CUDA_ARCHS)
  else
    _NVCC_VER_NUM := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1 \2/p' | awk '{printf "%d", $$1*100+$$2}')
    XQ_CUDA_ARCHS := $(shell awk -v v="$(if $(_NVCC_VER_NUM),$(_NVCC_VER_NUM),1208)" 'BEGIN{a=""; if(v<1300) a=a " 70"; a=a " 75 80 86"; if(v>=1108) a=a " 89"; if(v>=1208) a=a " 120"; sub(/^ /,"",a); print a}')
  endif
endif
# Optional single-arch override (e.g. `make CUDA_ARCH=sm_70`)
ifdef CUDA_ARCH
  _ARCH_CLEAN  := $(patsubst sm_%,%,$(CUDA_ARCH))
  NVCC_GENCODE := -gencode=arch=compute_$(_ARCH_CLEAN),code=sm_$(_ARCH_CLEAN)
else
  NVCC_GENCODE := $(foreach a,$(XQ_CUDA_ARCHS),-gencode=arch=compute_$(patsubst sm_%,%,$(a)),code=sm_$(patsubst sm_%,%,$(a)))
endif
NVCCFLAGS      ?= -O3 -std=c++17 -Wno-deprecated-gpu-targets -Xcompiler -Wall,-Wextra $(NVCC_GENCODE)
CXXFLAGS       ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -Werror

.PHONY: all cuda host-test py-test test clean

all: libxq_enc.so xq_enc_test xq_host_test libvtq_enc.so vtq_enc_test vtq_host_test

cuda: libxq_enc.so xq_enc_test libvtq_enc.so vtq_enc_test

libxq_enc.so: src/xq_encoder_cuda.cu include/xq/*.h
	$(NVCC) $(NVCCFLAGS) --shared -Xcompiler -fPIC -Iinclude src/xq_encoder_cuda.cu -o $@

xq_enc_test: src/xq_encoder_cuda.cu include/xq/*.h
	$(NVCC) $(NVCCFLAGS) -DXQ_ENC_MAIN=1 -Iinclude src/xq_encoder_cuda.cu -o $@

xq_host_test: tests/xq_host_test.cpp include/xq/*.h
	$(CXX) $(CXXFLAGS) -Iinclude tests/xq_host_test.cpp -o $@

libvtq_enc.so: src/vtq_encoder_sm70.cu include/vtq/vtq.h include/xq/vxq_v1.h
	$(NVCC) $(NVCCFLAGS) --shared -Xcompiler -fPIC -Iinclude src/vtq_encoder_sm70.cu -o $@

vtq_enc_test: src/vtq_encoder_sm70.cu include/vtq/vtq.h include/xq/vxq_v1.h
	$(NVCC) $(NVCCFLAGS) -DVTQ_ENC_MAIN=1 -Iinclude src/vtq_encoder_sm70.cu -o $@

vtq_host_test: tests/vtq_host_test.cpp include/vtq/vtq.h include/xq/vxq_v1.h
	$(CXX) $(CXXFLAGS) -Iinclude tests/vtq_host_test.cpp -o $@

host-test: xq_host_test vtq_host_test
	./xq_host_test
	./vtq_host_test

py-test:
	PYTHONPATH=python python3 -m xq --self-test
	python3 python/vtq_codec.py --self-test
	python3 -m unittest discover -s tests -p "test_*.py" -v

test: host-test py-test
	@if [ -x ./xq_enc_test ]; then ./xq_enc_test; fi
	@if [ -x ./vtq_enc_test ]; then ./vtq_enc_test; fi

clean:
	rm -f libxq_enc.so xq_enc_test xq_host_test libvtq_enc.so vtq_enc_test vtq_host_test
