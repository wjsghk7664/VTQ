execute_process(
  COMMAND "${PYTHON}" "${CODEC}" --dump-test-vectors "${VEC}"
  RESULT_VARIABLE rc_py
)
if(NOT rc_py EQUAL 0)
  message(FATAL_ERROR "Python test vector dump failed with exit code ${rc_py}")
endif()

execute_process(
  COMMAND "${HOST_TEST}" --check-vectors "${VEC}"
  RESULT_VARIABLE rc_cpp
)
if(NOT rc_cpp EQUAL 0)
  message(FATAL_ERROR "C++ cross-language vector verification failed with exit code ${rc_cpp}")
endif()
