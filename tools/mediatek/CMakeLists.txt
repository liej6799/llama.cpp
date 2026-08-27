set(TARGET ggml-mediatek-sample)
add_executable(${TARGET} mediatek-sample.cpp)
target_link_libraries(${TARGET} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)

set(TARGET_TYPES ggml-mediatek-types)
add_executable(${TARGET_TYPES} mediatek-types.cpp)
target_link_libraries(${TARGET_TYPES} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET_TYPES} PRIVATE cxx_std_17)

set(TARGET_BENCH ggml-mediatek-bench)
add_executable(${TARGET_BENCH} mediatek-bench.cpp)
target_link_libraries(${TARGET_BENCH} PRIVATE ggml ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET_BENCH} PRIVATE cxx_std_17)

if (LLAMA_TOOLS_INSTALL)
    install(TARGETS ${TARGET} ${TARGET_TYPES} ${TARGET_BENCH} RUNTIME)
endif()
