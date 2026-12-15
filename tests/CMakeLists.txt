include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
  URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(lumen-tests
  test_backend_buffer.cpp
  test_config.cpp
  test_kernels.cpp
  test_generate.cpp
  test_mapped_file.cpp
  test_sampler.cpp
  test_model.cpp
  test_prefill.cpp
  test_quant.cpp
  test_thread_pool.cpp
  test_tokenizer.cpp
)
target_link_libraries(lumen-tests PRIVATE lumen GTest::gtest_main)
target_compile_options(lumen-tests PRIVATE ${LUMEN_WARNINGS})

include(GoogleTest)
gtest_discover_tests(lumen-tests)
