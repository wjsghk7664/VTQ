execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "PYTHONPATH=${PYTHONPATH_DIR}"
          "${PYTHON}" -m xq --dump-test-vectors "${VEC}"
  RESULT_VARIABLE rc_py
)
if(NOT rc_py EQUAL 0)
  message(FATAL_ERROR "Python XQ v2.1 test vector dump failed with exit code ${rc_py}")
endif()

execute_process(
  COMMAND "${HOST_TEST}" --check-vectors "${VEC}"
  RESULT_VARIABLE rc_cpp
)
if(NOT rc_cpp EQUAL 0)
  message(FATAL_ERROR "C++ XQ v2.1 cross-language vector verification failed with exit code ${rc_cpp}")
endif()
