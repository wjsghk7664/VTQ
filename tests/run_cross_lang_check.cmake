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

set(VEC_IMAT "${VEC}.imat.bin")
execute_process(
  COMMAND "${PYTHON}" "${CODEC}" --dump-imatrix-test-vectors "${VEC_IMAT}"
  RESULT_VARIABLE rc_py_imat
)
if(NOT rc_py_imat EQUAL 0)
  message(FATAL_ERROR "Python VTQ 1.1 imatrix vector dump failed with exit code ${rc_py_imat}")
endif()

execute_process(
  COMMAND "${HOST_TEST}" --check-vectors "${VEC_IMAT}"
  RESULT_VARIABLE rc_cpp_imat
)
if(NOT rc_cpp_imat EQUAL 0)
  message(FATAL_ERROR "C++ VTQ 1.0 decoder verification on VTQ 1.1 imatrix vectors failed with exit code ${rc_cpp_imat}")
endif()
