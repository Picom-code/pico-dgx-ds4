add_library(glm_model STATIC dense_nvfp4.cu sample.cu model.cu)
target_include_directories(glm_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(glm_model PUBLIC glm_weights glm_mhc glm_kda glm_attn glm_experts dsgb10_comm_test)
set_target_properties(glm_model PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

add_executable(run_prompt tests/run_prompt.cu)
target_include_directories(run_prompt PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(run_prompt glm_model glm_dflash2)
