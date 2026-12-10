add_executable(dsgb10_rank main.cpp cmd.cpp serve.cpp)
target_link_libraries(dsgb10_rank PRIVATE dsmodel)

# host-only: the prefill interleave's chunk plan (interleave.h)
add_executable(interleave_test tests/interleave_test.cpp)
