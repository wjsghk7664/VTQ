cmake_minimum_required(VERSION 3.18)
project(vtq VERSION 1.1.0 LANGUAGES CXX)

option(VTQ_ENABLE_CUDA "Build Volta sm_70 CUDA encoder shared library and GPU self-test" ON)
option(VTQ_BUILD_TESTS "Build VTQ verification tests" ON)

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
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 70)
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)

    add_library(vtq_enc SHARED src/vtq_encoder_sm70.cu)
    target_link_libraries(vtq_enc PUBLIC vtq_headers)
    set_target_properties(vtq_enc PROPERTIES OUTPUT_NAME "vtq_enc")

    if(VTQ_BUILD_TESTS)
      add_executable(vtq_enc_test src/vtq_encoder_sm70.cu)
      target_compile_definitions(vtq_enc_test PRIVATE VTQ_ENC_MAIN=1)
      target_link_libraries(vtq_enc_test PRIVATE vtq_headers)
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
    target_compile_options(vtq_host_test PRIVATE /W4)
  else()
    target_compile_options(vtq_host_test PRIVATE -O3 -Wall -Wextra -Wpedantic)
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
    add_test(
      NAME vtq_1_1_imatrix_and_knapsack
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vtq_1_1.py
    )
    if(TARGET vtq_enc)
      set_tests_properties(
        vtq_1_1_imatrix_and_knapsack
        PROPERTIES ENVIRONMENT "VTQ_TEST_ENC_LIB=$<TARGET_FILE:vtq_enc>"
      )
    endif()
  endif()
endif()
