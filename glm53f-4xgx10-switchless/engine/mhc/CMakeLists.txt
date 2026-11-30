add_library(glm_mhc STATIC mhc.cu)
target_include_directories(glm_mhc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
set_target_properties(glm_mhc PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(test_mhc tests/test_mhc.cu)
target_include_directories(test_mhc PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(test_mhc glm_mhc glm_weights)
