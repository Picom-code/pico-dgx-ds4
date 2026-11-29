find_package(OpenMP REQUIRED)

add_library(glm_weights STATIC glw_loader.cpp safetensors.cpp)
target_include_directories(glm_weights PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(glm_weights PUBLIC cudart)

add_executable(glw_convert glw_convert.cpp)
target_include_directories(glw_convert PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(glw_convert glm_weights glm_kda OpenMP::OpenMP_CXX)

add_executable(dflash2_pack dflash2_pack.cpp)
target_include_directories(dflash2_pack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(dflash2_pack glm_weights glm_kda)
