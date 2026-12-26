cmake_minimum_required(VERSION 3.18)
project(vtq VERSION 1.1.0 LANGUAGES CXX)

option(VTQ_ENABLE_CUDA "Build multi-architecture CUDA encoder shared library and GPU self-test" ON)
option(VTQ_BUILD_TESTS "Build VTQ verification tests" ON)
option(VTQ_WERROR "Treat compiler warnings as errors" OFF)

set(VTQ_CUDA_ARCHS "" CACHE STRING
    "Semicolon-separated CUDA SM architectures to compile (empty = auto-detect supported subset of 70;75;80;86;89;120; e.g. 70;75;80;86;89;120a)")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(vtq_headers INTERFACE)
target_include_directories(vtq_headers INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

if(VTQ_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    # Distinguish an explicit user -DCMAKE_CUDA_ARCHITECTURES=... from both CMake's CMP0104
    # compiler default and VTQ's own cached selection across repeat configures.
    set(_vtq_user_cmake_cuda_archs "")
    if(DEFINED CMAKE_CUDA_ARCHITECTURES
       AND NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL ""
       AND (NOT DEFINED _VTQ_MANAGED_CUDA_ARCHS OR NOT "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "${_VTQ_MANAGED_CUDA_ARCHS}"))
      set(_vtq_user_cmake_cuda_archs "${CMAKE_CUDA_ARCHITECTURES}")
    endif()

    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    set(_vtq_use_manual_gencode OFF)
    set(_vtq_arch_list "${VTQ_CUDA_ARCHS}")
    if(NOT "${_vtq_user_cmake_cuda_archs}" STREQUAL "")
      set(_vtq_arch_list "${_vtq_user_cmake_cuda_archs}")
    endif()

    if("${_vtq_arch_list}" STREQUAL "")
      # Intersect default target ladder with architectures supported by the installed NVCC version:
      set(_vtq_arch_list)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "13.0")
        list(APPEND _vtq_arch_list 70)
      endif()
      list(APPEND _vtq_arch_list 75 80 86)
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "11.8")
        list(APPEND _vtq_arch_list 89)
      endif()
      if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
        list(APPEND _vtq_arch_list 120)
      endif()
      message(STATUS "VTQ auto-selected CUDA architectures for NVCC ${CMAKE_CUDA_COMPILER_VERSION}: ${_vtq_arch_list}")
    endif()

    # Handle architecture suffixes like 120a on CMake < 3.31 cleanly via explicit -gencode flags:
    set(_vtq_has_a_suffix OFF)
    foreach(_arch IN LISTS _vtq_arch_list)
      if(_arch MATCHES "[0-9]+a$")
        set(_vtq_has_a_suffix ON)
      endif()
    endforeach()

    if(_vtq_has_a_suffix AND CMAKE_VERSION VERSION_LESS "3.31")
      set(_vtq_use_manual_gencode ON)
      set(CMAKE_CUDA_ARCHITECTURES OFF CACHE STRING "CUDA architectures (managed by VTQ manual gencode)" FORCE)
      set(_VTQ_MANAGED_CUDA_ARCHS "OFF" CACHE INTERNAL "VTQ-managed CMAKE_CUDA_ARCHITECTURES sentinel" FORCE)
    elseif("${_vtq_user_cmake_cuda_archs}" STREQUAL "")
      set(CMAKE_CUDA_ARCHITECTURES "${_vtq_arch_list}" CACHE STRING "CUDA architectures (managed by VTQ)" FORCE)
      set(_VTQ_MANAGED_CUDA_ARCHS "${_vtq_arch_list}" CACHE INTERNAL "VTQ-managed CMAKE_CUDA_ARCHITECTURES sentinel" FORCE)
    else()
      set(CMAKE_CUDA_ARCHITECTURES "${_vtq_arch_list}")
      unset(_VTQ_MANAGED_CUDA_ARCHS CACHE)
    endif()

    set(_vtq_cuda_flags -Wno-deprecated-gpu-targets)
    if(_vtq_use_manual_gencode)
      foreach(_arch IN LISTS _vtq_arch_list)
        string(REGEX REPLACE "^sm_" "" _arch_clean "${_arch}")
        # Single-token -gencode=... prevents CMake target_compile_options() option deduplication:
        list(APPEND _vtq_cuda_flags "-gencode=arch=compute_${_arch_clean},code=sm_${_arch_clean}")
      endforeach()
    endif()

    if(MSVC)
      list(APPEND _vtq_cuda_flags -Xcompiler=/W4)
      if(VTQ_WERROR)
        list(APPEND _vtq_cuda_flags -Xcompiler=/WX)
      endif()
    else()
      list(APPEND _vtq_cuda_flags -Xcompiler=-Wall,-Wextra)
      if(VTQ_WERROR)
        list(APPEND _vtq_cuda_flags -Xcompiler=-Werror)
      endif()
    endif()

    add_library(vtq_enc SHARED src/vtq_encoder_sm70.cu)
    target_link_libraries(vtq_enc PUBLIC vtq_headers)
    target_compile_options(vtq_enc PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_vtq_cuda_flags}>)
    set_target_properties(vtq_enc PROPERTIES OUTPUT_NAME "vtq_enc")

    if(VTQ_BUILD_TESTS)
      add_executable(vtq_enc_test src/vtq_encoder_sm70.cu)
      target_compile_definitions(vtq_enc_test PRIVATE VTQ_ENC_MAIN=1)
      target_link_libraries(vtq_enc_test PRIVATE vtq_headers)
      target_compile_options(vtq_enc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${_vtq_cuda_flags}>)
    endif()
  else()
    message(STATUS "CUDA compiler not found; building host-only VTQ targets.")
  endif()
endif()

if(VTQ_BUILD_TESTS)
  enable_testing()
  add_executable(vtq_host_test tests/vtq_host_test.cpp)
  target_link_libraries(vtq_host_test PRIVATE vtq_headers)
  if(MSVC)
    target_compile_options(vtq_host_test PRIVATE /W4 $<$<BOOL:${VTQ_WERROR}>:/WX>)
  else()
    target_compile_options(vtq_host_test PRIVATE -O3 -Wall -Wextra -Wpedantic $<$<BOOL:${VTQ_WERROR}>:-Werror>)
  endif()
  add_test(NAME vtq_host_test COMMAND vtq_host_test)

  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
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
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vtq_v11.py")
      add_test(
        NAME vtq_v11_suite
        COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_CURRENT_SOURCE_DIR}/tests -p "test_*.py" -v
      )
    endif()
  endif()
endif()
