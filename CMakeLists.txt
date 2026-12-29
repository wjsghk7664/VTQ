cmake_minimum_required(VERSION 3.18)
project(xq VERSION 4.0.0 LANGUAGES CXX)

# Legacy VTQ 1.0/1.1 option defaults (only apply when explicit XQ_* option is unset):
set(_xq_default_enable_cuda ON)
if(DEFINED VTQ_ENABLE_CUDA)
  set(_xq_default_enable_cuda "${VTQ_ENABLE_CUDA}")
endif()
set(_xq_default_build_tests ON)
if(DEFINED VTQ_BUILD_TESTS)
  set(_xq_default_build_tests "${VTQ_BUILD_TESTS}")
endif()
set(_xq_default_werror OFF)
if(DEFINED VTQ_WERROR)
  set(_xq_default_werror "${VTQ_WERROR}")
endif()
set(_xq_default_cuda_archs "")
if(DEFINED VTQ_CUDA_ARCHS AND NOT "${VTQ_CUDA_ARCHS}" STREQUAL "")
  set(_xq_default_cuda_archs "${VTQ_CUDA_ARCHS}")
endif()

option(XQ_ENABLE_CUDA "Build multi-architecture CUDA encoder shared libraries and GPU self-tests" ${_xq_default_enable_cuda})
option(XQ_BUILD_TESTS "Build XQ v3.0 and legacy VTQ 1.0/1.1 verification tests" ${_xq_default_build_tests})
option(XQ_WERROR "Treat compiler warnings as errors" ${_xq_default_werror})

set(XQ_CUDA_ARCHS "${_xq_default_cuda_archs}" CACHE STRING
    "Semicolon-separated CUDA SM architectures to compile (empty = auto-detect supported subset of 70;75;80;86;89;120; e.g. 70;75;80;86;89;120a)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(xq_headers INTERFACE)
target_include_directories(xq_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
add_library(vtq_headers ALIAS xq_headers)

if(XQ_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Distinguish an explicit user -DCMAKE_CUDA_ARCHITECTURES=... from both CMake's CMP0104
    # compiler default and XQ/VTQ's own cached selection across repeat configures.
    set(_xq_user_cmake_cuda_archs "")
    if(DEFINED CMAKE_CUDA_ARCHITECTURES
       AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL ""
       AND (NOT DEFINED _VTQ_MANAGED_CUDA_ARCHS OR NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${_VTQ_MANAGED_CUDA_ARCHS}"))
      set(_xq_user_cmake_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    set(_xq_use_manual_gencode OFF)
    set(_xq_arch_list "${XQ_CUDA_ARCHS}")
    if(NOT "${_xq_user_cmake_cuda_archs}" STREQUAL "")
      set(_xq_arch_list "${_xq_user_cmake_cuda_archs}")
    endif()

    if("${_xq_arch_list}" STREQUAL "")
      # Intersect default target ladder with architectures supported by the installed NVCC version:
      set(_xq_arch_list)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
        list(APPEND _xq_arch_list 70)
      endif()
      list(APPEND _xq_arch_list 75 80 86)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
        list(APPEND _xq_arch_list 89)
      endif()
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND _xq_arch_list 120)
      endif()
      message(STATUS "XQ/VTQ auto-selected CUDA architectures for NVCC ${CMAKE_CUDA_COMPILER_VERSION}: ${_xq_arch_list}")
    endif()

    # Handle architecture suffixes like 120a on CMake < 3.31 cleanly via explicit -gencode flags:
    set(_xq_has_a_suffix OFF)
    foreach(_arch IN LISTS _xq_arch_list)
      if(_arch MATCHES "[0-9]+a$")
        set(_xq_has_a_suffix ON)
      endif()
    endforeach()

    if(_xq_has_a_suffix AND CMAKE_VERSION VERSION_LESS "3.31")
      set(_xq_use_manual_gencode ON)
      set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "CUDA architectures (managed by XQ manual gencode)" FORCE)
      set(_VTQ_MANAGED_CUDA_ARCHS "OFF" CACHE INTERNAL "XQ-managed CMAKE_CUDA_ARCHITECTURES sentinel" FORCE)
    elseif("${_xq_user_cmake_cuda_archs}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "${_xq_arch_list}" CACHE STRING "CUDA architectures (managed by XQ)" FORCE)
      set(_VTQ_MANAGED_CUDA_ARCHS "${_xq_arch_list}" CACHE INTERNAL "XQ-managed CMAKE_CUDA_ARCHITECTURES sentinel" FORCE)
    else()
      set(CMAKE_CUDA_ARCHITECTURES "${_xq_arch_list}")
      unset(_VTQ_MANAGED_CUDA_ARCHS CACHE)
    endif()

    set(_xq_cuda_flags -Wno-deprecated-gpu-targets)
    if(_xq_use_manual_gencode)
      foreach(_arch IN LISTS _xq_arch_list)
        string(REGEX REPLACE "^sm_" "" _arch_clean "${_arch}")
        # Single-token -gencode=... prevents CMake target_compile_options() option deduplication:
        list(APPEND _xq_cuda_flags "-gencode=arch=compute_${_arch_clean},code=sm_${_arch_clean}")
      endforeach()
    endif()

    if(MSVC)
      list(APPEND _xq_cuda_flags -Xcompiler=/W4 -Xcompiler=/utf-8)
      if(XQ_WERROR)
        list(APPEND _xq_cuda_flags -Xcompiler=/WX)
      endif()
    else()
      list(APPEND _xq_cuda_flags -Xcompiler=-Wall,-Wextra)
      if(XQ_WERROR)
        list(APPEND _xq_cuda_flags -Xcompiler=-Werror)
      endif()
    endif()

    # XQ v3.0 Multi-Architecture CUDA Encoder (`libxq_enc.so` / `xq_enc.dll`):
    add_library(xq_enc SHARED src/xq_encoder_cuda.cu)
    target_link_libraries(xq_enc PUBLIC xq_headers)
    target_compile_options(xq_enc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_xq_cuda_flags}>)
    set_target_properties(xq_enc PROPERTIES OUTPUT_NAME "xq_enc")

    # Legacy VTQ 1.0/1.1 (VXQ v1) Multi-Architecture CUDA Encoder:
    add_library(vtq_enc SHARED src/vtq_encoder_sm70.cu)
    target_link_libraries(vtq_enc PUBLIC xq_headers)
    target_compile_options(vtq_enc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_xq_cuda_flags}>)
    set_target_properties(vtq_enc PROPERTIES OUTPUT_NAME "vtq_enc")

    if(XQ_BUILD_TESTS)
      add_executable(xq_enc_test src/xq_encoder_cuda.cu)
      target_compile_definitions(xq_enc_test PRIVATE XQ_ENC_MAIN=1)
      target_link_libraries(xq_enc_test PRIVATE xq_headers)
      target_compile_options(xq_enc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_xq_cuda_flags}>)

      add_executable(vtq_enc_test src/vtq_encoder_sm70.cu)
      target_compile_definitions(vtq_enc_test PRIVATE VTQ_ENC_MAIN=1)
      target_link_libraries(vtq_enc_test PRIVATE xq_headers)
      target_compile_options(vtq_enc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_xq_cuda_flags}>)
    endif()
  else()
    message(STATUS "CUDA compiler not found; building host-only XQ/VTQ targets.")
  endif()
endif()

if(XQ_BUILD_TESTS)
  enable_testing()

  add_executable(xq_host_test tests/xq_host_test.cpp)
  target_link_libraries(xq_host_test PRIVATE xq_headers)
  if(MSVC)
    target_compile_options(xq_host_test PRIVATE /W4 /utf-8 $<$<BOOL:${XQ_WERROR}>:/WX>)
  else()
    target_compile_options(xq_host_test PRIVATE -O3 -Wall -Wextra -Wpedantic $<$<BOOL:${XQ_WERROR}>:-Werror>)
  endif()
  add_test(NAME xq_host_test COMMAND xq_host_test)

  add_executable(vtq_host_test tests/vtq_host_test.cpp)
  target_link_libraries(vtq_host_test PRIVATE xq_headers)
  if(MSVC)
    target_compile_options(vtq_host_test PRIVATE /W4 /utf-8 $<$<BOOL:${XQ_WERROR}>:/WX>)
  else()
    target_compile_options(vtq_host_test PRIVATE -O3 -Wall -Wextra -Wpedantic $<$<BOOL:${XQ_WERROR}>:-Werror>)
  endif()
  add_test(NAME vtq_host_test COMMAND vtq_host_test)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(
      NAME xq_python_selftest
      COMMAND ${CMAKE_COMMAND} -E env PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/python
        ${Python3_EXECUTABLE} -m xq --self-test
    )
    add_test(
      NAME xq_cross_lang_parity
      COMMAND ${CMAKE_COMMAND}
        -DPYTHON=${Python3_EXECUTABLE}
        -DPYTHONPATH_DIR=${CMAKE_CURRENT_SOURCE_DIR}/python
        -DHOST_TEST=$<TARGET_FILE:xq_host_test>
        -DVEC=${CMAKE_CURRENT_BINARY_DIR}/xq_v22_test_vectors.bin
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_xq_cross_lang_check.cmake
    )
    add_test(
      NAME vtq_python_codec_selftest
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/vtq_codec.py --self-test
    )
    add_test(
      NAME vtq_cross_lang_parity
      COMMAND ${CMAKE_COMMAND}
        -DPYTHON=${Python3_EXECUTABLE}
        -DCODEC=${CMAKE_CURRENT_SOURCE_DIR}/python/vtq_codec.py
        -DHOST_TEST=$<TARGET_FILE:vtq_host_test>
        -DVEC=${CMAKE_CURRENT_BINARY_DIR}/vtq_test_vectors.bin
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_cross_lang_check.cmake
    )
    if(TARGET xq_enc)
      add_test(
        NAME xq_shared_lib_symbols
        COMMAND ${Python3_EXECUTABLE} -c
          "import ctypes, sys; lib = ctypes.CDLL(sys.argv[1]); syms = ['xq_encode_trellis_cuda','xq_encode_trellis_cuda_device','xq_encode_bxq_mxfp4_cuda','xq_encode_bxq_nvfp4_cuda','xq_encode_bxq_mxfp6_cuda','xq_forge_v2_block128_cuda_device','xq_forge_v2_block128_cuda','xq_forge_v4_block128_cuda_device','xq_forge_v4_block128_cuda','xq_encode_txq_w16_cuda_device','xq_encode_txq_w16_cuda','xq_encode_txq_w16_fisher_cuda_device','xq_encode_txq_w16_fisher_cuda','xq_txq_release_workspace']; [getattr(lib, s) for s in syms]; print('[PASS] Exported', len(syms), 'XQ C ABI symbols')"
          $<TARGET_FILE:xq_enc>
      )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vtq_v11.py")
      add_test(
        NAME vtq_v11_suite
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py" -v
      )
    endif()
  endif()
endif()
