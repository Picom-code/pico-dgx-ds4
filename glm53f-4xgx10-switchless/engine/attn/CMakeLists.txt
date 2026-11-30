find_package(CUDAToolkit REQUIRED)
add_library(glm_attn STATIC dsa.cu)
target_include_directories(glm_attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(glm_attn PUBLIC glm_kda CUDA::cublas)
set_target_properties(glm_attn PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(test_dsa_layer3 tests/test_dsa_layer3.cu)
target_include_directories(test_dsa_layer3 PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(test_dsa_layer3 glm_attn glm_weights)
