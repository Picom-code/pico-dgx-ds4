add_library(glm_kda STATIC kda_kernels.cu ../weights/safetensors.cpp)
target_include_directories(glm_kda PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
set_target_properties(glm_kda PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(bench_kda_layer0 tests/bench_kda_layer0.cu)
target_link_libraries(bench_kda_layer0 glm_kda)
