add_executable(glm53f_rank main.cpp)
target_include_directories(glm53f_rank PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/.. ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
target_link_libraries(glm53f_rank glm_model glm_dflash2 pthread)
