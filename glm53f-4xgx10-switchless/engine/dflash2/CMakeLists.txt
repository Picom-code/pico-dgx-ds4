add_library(glm_dflash2 STATIC dflash2.cu)
target_include_directories(glm_dflash2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(glm_dflash2 PUBLIC glm_kda glm_weights dsgb10_comm_test)
set_target_properties(glm_dflash2 PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
